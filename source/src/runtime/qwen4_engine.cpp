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
    const u32 ple_hist = (qwen_cfg_.ple_conv_kernel_size > 0 && qwen_cfg_.ngram_size > 0)
        ? (qwen_cfg_.ple_conv_kernel_size - 1) * qwen_cfg_.ngram_size + 1
        : 1;
    ple_conv_buf_.assign(static_cast<size_t>(ple_hist) * hc_dim, 0.0f);
    ple_conv_pos_ = 0;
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
    ple_conv_pos_ = 0;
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

Status Qwen4Engine::run_hyper_conn_mix(
    const std::string& norm_name,
    const std::string& down_name,
    const std::string& up_name,
    bool has_inject,
    const std::vector<f32>& streams_in,
    std::vector<f32>& layer_in,
    std::vector<f32>& inject_out) {

    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 lr = qwen_cfg_.hc_lowrank;

    const auto* norm_info = model_set_.find_tensor(norm_name);
    if (!norm_info) return Status::error(StatusCode::InvalidArgument, "Missing: " + norm_name);
    auto norm_v = mmap_loader_.get_tensor_view(*norm_info);
    if (!norm_v.is_ok()) return norm_v.status();
    const f32* norm_w = reinterpret_cast<const f32*>(norm_v.value().data);

    // 1. Grouped RMSNorm per stream [hc, hs]
    std::vector<f32> xn(hc_dim);
    for (u32 c = 0; c < hc; ++c) {
        cpu::rmsnorm_avx2(
            streams_in.data() + static_cast<size_t>(c) * hs,
            norm_w + static_cast<size_t>(c) * hs,
            xn.data() + static_cast<size_t>(c) * hs,
            hs,
            qwen_cfg_.rms_norm_eps);
    }

    // 2. down_inject: [hc_dim, lr (+ hc)] -> out_dim = lr + (has_inject ? hc : 0)
    const u32 down_rows = has_inject ? (lr + hc) : lr;
    std::vector<f32> down_out(down_rows, 0.0f);
    Status st = gemv_tensor(down_name, xn.data(), down_out.data(), down_rows, hc_dim);
    if (!st.is_ok()) return st;

    if (has_inject) {
        inject_out.resize(hc);
        for (u32 c = 0; c < hc; ++c) {
            inject_out[c] = down_out[lr + c];
        }
    }

    // 3. lo = silu(lo * (1 / hc)), gate = W_up * lo
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    for (u32 i = 0; i < lr; ++i) {
        const f32 v = down_out[i] * inv_hc;
        down_out[i] = v / (1.0f + std::exp(-v));
    }

    std::vector<f32> gate(hc_dim, 0.0f);
    st = gemv_tensor(up_name, down_out.data(), gate.data(), hc_dim, lr);
    if (!st.is_ok()) return st;

    // 4. mixed = (1 / hc) * sum_{c=0..hc-1} (xn[c] * sigmoid(gate[c]))
    std::fill(layer_in.begin(), layer_in.end(), 0.0f);
    for (u32 c = 0; c < hc; ++c) {
        const f32* x_c = xn.data() + static_cast<size_t>(c) * hs;
        const f32* g_c = gate.data() + static_cast<size_t>(c) * hs;
        for (u32 i = 0; i < hs; ++i) {
            const f32 sg = 1.0f / (1.0f + std::exp(-g_c[i]));
            layer_in[i] += inv_hc * (x_c[i] * sg);
        }
    }
    return Status::ok();
}

void Qwen4Engine::run_hyper_conn_combine(
    const std::vector<f32>& block_out,
    const std::vector<f32>& inject,
    std::vector<f32>& streams_inout) {

    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    for (u32 c = 0; c < hc; ++c) {
        const f32 w = 2.0f / (1.0f + std::exp(-inject[c] * inv_hc));
        f32* dst = streams_inout.data() + static_cast<size_t>(c) * hs;
        for (u32 i = 0; i < hs; ++i) {
            dst[i] += w * block_out[i];
        }
    }
}

Status Qwen4Engine::run_ple_layer(u32 layer_idx, std::vector<f32>& streams_inout) {
    if (!ple_pager_ || !ple_pager_->is_open()) {
        return Status::ok();
    }
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 n_gram = qwen_cfg_.ngram_size;
    const u32 per_gram = qwen_cfg_.heads_per_ngram;
    const u32 n_heads = (n_gram > 1) ? (n_gram - 1) * per_gram : 0;
    const u32 hdim = qwen_cfg_.ple_embed_dim;
    if (n_heads == 0 || qwen_cfg_.ple_layer_multipliers.size() < n_gram ||
        qwen_cfg_.ple_head_offsets.size() < n_heads ||
        qwen_cfg_.ple_head_vocab_sizes.size() < n_heads) {
        return Status::ok();
    }

    // 1. N-gram hash lookup with EOS reset
    const u32 eos = qwen_cfg_.ple_eos_token_id;
    std::vector<u32> ctx(n_gram, eos);
    ctx[0] = token_history_.back();
    bool cut = false;
    for (u32 s = 1; s < n_gram; ++s) {
        u32 t = eos;
        if (!cut && token_history_.size() > s) {
            t = token_history_[token_history_.size() - 1 - s];
            if (t == eos) cut = true;
        } else {
            cut = true;
        }
        ctx[s] = cut ? eos : t;
    }

    std::vector<f32> emb(static_cast<size_t>(n_heads) * hdim, 0.0f);
    const u64 row_bytes = cpu::ggml_row_bytes(static_cast<u32>(GGMLType::IQ4_NL), hdim);
    std::vector<u8> raw_row(row_bytes);

    for (u32 n = 2; n <= n_gram; ++n) {
        u64 mixed = static_cast<u64>(ctx[0]) * qwen_cfg_.ple_layer_multipliers[0];
        for (u32 j = 1; j < n; ++j) {
            mixed ^= static_cast<u64>(ctx[j]) * qwen_cfg_.ple_layer_multipliers[j];
        }
        const u32 base = (n - 2) * per_gram;
        for (u32 g = 0; g < per_gram; ++g) {
            const u32 hi = base + g;
            const u64 row_idx = (mixed % qwen_cfg_.ple_head_vocab_sizes[hi]) + qwen_cfg_.ple_head_offsets[hi];
            Status rst = ple_pager_->read_bytes(row_idx * row_bytes, raw_row.data(), raw_row.size());
            if (!rst.is_ok()) return rst;
            Status dst = dequantize_row_to_f32(
                GGMLType::IQ4_NL, raw_row.data(), emb.data() + static_cast<size_t>(hi) * hdim, hdim);
            if (!dst.is_ok()) return dst;
        }
    }

    // 2. Project key [hc_dim] and value [hs]
    const std::string p = "blk." + std::to_string(layer_idx) + ".";
    std::vector<f32> key(hc_dim, 0.0f);
    std::vector<f32> value(hs, 0.0f);
    Status st = gemv_tensor(p + "ple_key.weight", emb.data(), key.data(), hc_dim, n_heads * hdim);
    if (!st.is_ok()) return st;
    st = gemv_tensor(p + "ple_value.weight", emb.data(), value.data(), hs, n_heads * hdim);
    if (!st.is_ok()) return st;

    auto nk_v = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ple_norm_key.weight"));
    auto nq_v = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ple_norm_query.weight"));
    auto nc_v = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ple_norm_conv.weight"));
    auto cv_v = mmap_loader_.get_tensor_view(*model_set_.find_tensor(p + "ple_conv1d.weight"));
    if (!nk_v.is_ok() || !nq_v.is_ok() || !nc_v.is_ok() || !cv_v.is_ok()) {
        return Status::error(StatusCode::IntegrityError, "Missing PLE tensors");
    }
    const f32* nk_w = reinterpret_cast<const f32*>(nk_v.value().data);
    const f32* nq_w = reinterpret_cast<const f32*>(nq_v.value().data);
    const f32* nc_w = reinterpret_cast<const f32*>(nc_v.value().data);

    // 3. Grouped RMSNorm on key and query + per-stream signed-sqrt sigmoid gate
    std::vector<f32> key_norm(hc_dim), qry_norm(hc_dim), gated(hc_dim), norm_conv(hc_dim);
    const f32 inv_sqrt_hs = 1.0f / std::sqrt(static_cast<f32>(hs));
    for (u32 c = 0; c < hc; ++c) {
        const size_t off = static_cast<size_t>(c) * hs;
        cpu::rmsnorm_avx2(key.data() + off, nk_w + off, key_norm.data() + off, hs, qwen_cfg_.rms_norm_eps);
        cpu::rmsnorm_avx2(streams_inout.data() + off, nq_w + off, qry_norm.data() + off, hs, qwen_cfg_.rms_norm_eps);
        f32 dot = 0.0f;
        for (u32 i = 0; i < hs; ++i) {
            dot += key_norm[off + i] * qry_norm[off + i];
        }
        const f32 s = dot * inv_sqrt_hs;
        const f32 mag = std::sqrt((std::max)(std::abs(s), 1e-6f));
        const f32 sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const f32 gate = 1.0f / (1.0f + std::exp(-(sgn * mag)));
        for (u32 i = 0; i < hs; ++i) {
            gated[off + i] = value[i] * gate;
        }
        cpu::rmsnorm_avx2(gated.data() + off, nc_w + off, norm_conv.data() + off, hs, qwen_cfg_.rms_norm_eps);
    }

    // 4. Dilated depthwise causal conv1d (kern=4, dil=ngram_size=3) + SiLU
    const u32 kern = qwen_cfg_.ple_conv_kernel_size;
    const u32 dil = n_gram;
    const u32 ring_len = static_cast<u32>(ple_conv_buf_.size() / hc_dim);
    std::memcpy(ple_conv_buf_.data() + static_cast<size_t>(ple_conv_pos_) * hc_dim,
                norm_conv.data(), hc_dim * sizeof(f32));

    // Dequantize ple_conv1d.weight [kern, hc_dim] (BF16)
    const auto* cv_info = model_set_.find_tensor(p + "ple_conv1d.weight");
    std::vector<f32> cv_w(static_cast<size_t>(kern) * hc_dim, 0.0f);
    st = dequantize_row_to_f32(cv_info->type, cv_v.value().data, cv_w.data(), kern * hc_dim);
    if (!st.is_ok()) return st;

    std::vector<f32> conv_out(hc_dim, 0.0f);
    for (u32 k = 0; k < kern; ++k) {
        const u32 lag = (kern - 1 - k) * dil;
        if (lag <= token_history_.size() - 1) {
            const u32 slot = (ple_conv_pos_ + ring_len - (lag % ring_len)) % ring_len;
            const f32* hist_ptr = ple_conv_buf_.data() + static_cast<size_t>(slot) * hc_dim;
            for (u32 c = 0; c < hc_dim; ++c) {
                conv_out[c] += hist_ptr[c] * cv_w[static_cast<size_t>(c) * kern + k];
            }
        }
    }
    ple_conv_pos_ = (ple_conv_pos_ + 1) % ring_len;

    for (u32 c = 0; c < hc_dim; ++c) {
        const f32 v = conv_out[c];
        const f32 sv = v / (1.0f + std::exp(-v));
        streams_inout[c] += gated[c] + sv;
    }
    if (cfg_.dump_trace && token_history_.size() == 1) {
        printf("[TRACE] L1 ple_embd=[%.4f, %.4f, %.4f] ple_val=[%.4f, %.4f, %.4f] ple_conv=[%.4f, %.4f, %.4f]\n",
               emb[0], emb[1], emb[2], value[0], value[1], value[2], conv_out[0], conv_out[1], conv_out[2]);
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

    if (cfg_.dump_trace && pos == 0) {
        printf("[TRACE] tok_id=%u emb=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
               token_id, tok_emb[0], tok_emb[1], tok_emb[2],
               tok_emb[hs - 3], tok_emb[hs - 2], tok_emb[hs - 1]);
    }

    for (u32 b = 0; b < hc; ++b) {
        std::memcpy(streams_.data() + static_cast<size_t>(b) * hs, tok_emb.data(), hs * sizeof(f32));
    }

    // 2. 40 Transformer / Hybrid Layers
    std::vector<f32> inject_w(hc, 0.0f);
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";

        // 2a. PLE N-gram injection BEFORE attention at PLE layer (layer 1)
        if (qwen_cfg_.has_ple_layer(l)) {
            st = run_ple_layer(l, streams_);
            if (!st.is_ok()) return st;
        }

        // 2b. Hyper-Connection Attention Mix
        st = run_hyper_conn_mix(
            p + "hc_attn_norm.weight",
            p + "hc_attn_down_inject.weight",
            p + "hc_attn_up.weight",
            true,
            streams_, layer_in_, inject_w);
        if (!st.is_ok()) return st;
        if (cfg_.dump_trace && pos == 0 && l < 5) {
            printf("[TRACE] L%u hc_mixed_attn=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f] inject=[%.4f, %.4f, %.4f, %.4f]\n",
                   l, layer_in_[0], layer_in_[1], layer_in_[2],
                   layer_in_[hs - 3], layer_in_[hs - 2], layer_in_[hs - 1],
                   inject_w[0], inject_w[1], inject_w[2], inject_w[3]);
        }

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
            dp.a_is_precomputed_neg_exp = true;
            dp.gate_is_sigmoid = true;

            std::vector<f32> ssm_val(val_dim, 0.0f);
            if (cfg_.dump_trace && pos == 0 && l == 0) {
                printf("[TRACE] L0 qkvz=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                       qkv_gate[0], qkv_gate[1], qkv_gate[2],
                       qkv_gate[conv_dim + val_dim - 3], qkv_gate[conv_dim + val_dim - 2], qkv_gate[conv_dim + val_dim - 1]);
                printf("[TRACE] L0 ba=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                       beta_alpha[0], beta_alpha[1], beta_alpha[2],
                       beta_alpha[61], beta_alpha[62], beta_alpha[63]);
            }
            st = recurrent::deltanet_step(
                deltanet_states_[l], dp,
                qkv_gate.data(),
                beta_alpha.data() + qwen_cfg_.linear_num_value_heads,
                beta_alpha.data(),
                qkv_gate.data() + conv_dim,
                ssm_val.data());
            if (!st.is_ok()) return st;
            if (cfg_.dump_trace && pos == 0 && l == 0) {
                printf("[TRACE] L0 ssm_val=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                       ssm_val[0], ssm_val[1], ssm_val[2],
                       ssm_val[val_dim - 3], ssm_val[val_dim - 2], ssm_val[val_dim - 1]);
            }

            st = gemv_tensor(p + "ssm_out.weight", ssm_val.data(), attn_out_.data(), hs, val_dim);
            if (!st.is_ok()) return st;
        }

        // 2c. Hyper-Connection Attention Combine
        if (cfg_.dump_trace && pos == 0 && l < 3) {
            printf("[TRACE] L%u attn_out=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                   l, attn_out_[0], attn_out_[1], attn_out_[2],
                   attn_out_[hs - 3], attn_out_[hs - 2], attn_out_[hs - 1]);
        }
        run_hyper_conn_combine(attn_out_, inject_w, streams_);
        if (cfg_.dump_trace && pos == 0 && l < 3) {
            printf("[TRACE] L%u hc_combine_attn=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                   l, streams_[0], streams_[1], streams_[2],
                   streams_[hc * hs - 3], streams_[hc * hs - 2], streams_[hc * hs - 1]);
        }

        // 2d. Hyper-Connection FFN Mix
        st = run_hyper_conn_mix(
            p + "hc_ffn_norm.weight",
            p + "hc_ffn_down_inject.weight",
            p + "hc_ffn_up.weight",
            true,
            streams_, layer_in_, inject_w);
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

        // 2f. Hyper-Connection FFN Combine
        if (cfg_.dump_trace && pos == 0 && l < 3) {
            printf("[TRACE] L%u moe_out=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                   l, moe_out_[0], moe_out_[1], moe_out_[2],
                   moe_out_[hs - 3], moe_out_[hs - 2], moe_out_[hs - 1]);
        }
        run_hyper_conn_combine(moe_out_, inject_w, streams_);
        if (cfg_.dump_trace && pos == 0 && l < 5) {
            printf("[TRACE] L%u l_last=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                   l, streams_[0], streams_[1], streams_[2],
                   streams_[hc * hs - 3], streams_[hc * hs - 2], streams_[hc * hs - 1]);
        }
    }

    // 3. Output Hyper-Connection Final Mixer + LM Head [2048 -> 248320]
    st = run_hyper_conn_mix(
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        false,
        streams_, layer_in_, inject_w);
    if (!st.is_ok()) return st;
    if (cfg_.dump_trace && pos == 0) {
        printf("[TRACE] result_norm=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
               layer_in_[0], layer_in_[1], layer_in_[2],
               layer_in_[hs - 3], layer_in_[hs - 2], layer_in_[hs - 1]);
    }

    st = gemv_tensor("output.weight", layer_in_.data(), logits_.data(), qwen_cfg_.vocab_size, hs);
    if (!st.is_ok()) return st;
    if (cfg_.dump_trace && pos == 0) {
        printf("[TRACE] result_output=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
               logits_[0], logits_[1], logits_[2],
               logits_[qwen_cfg_.vocab_size - 3], logits_[qwen_cfg_.vocab_size - 2], logits_[qwen_cfg_.vocab_size - 1]);
    }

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

    const std::string formatted = cfg_.raw_prompt ? prompt : tokenizer_.format_chatml({{"user", prompt}}, true);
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
