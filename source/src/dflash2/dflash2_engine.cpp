// WinInfer Campaign 020/021: DFlash2 5-Layer Draft Engine Implementation

#include "wininfer/dflash2/dflash2_engine.hpp"
#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/quant/quant_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>

namespace wininfer::dflash2 {

namespace {

inline f64 elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void apply_neox_rope_inplace(f32* vec, u32 num_heads, u32 head_dim, u32 pos, f32 freq_base) noexcept {
    const u32 half = head_dim / 2u;
    for (u32 h = 0; h < num_heads; ++h) {
        f32* vh = vec + static_cast<size_t>(h) * head_dim;
        for (u32 i = 0; i < half; ++i) {
            const f32 inv_freq = std::pow(freq_base, -static_cast<f32>(2u * i) / static_cast<f32>(head_dim));
            const f32 angle = static_cast<f32>(pos) * inv_freq;
            const f32 c = std::cos(angle);
            const f32 s = std::sin(angle);
            const f32 x0 = vh[i];
            const f32 x1 = vh[i + half];
            vh[i] = x0 * c - x1 * s;
            vh[i + half] = x0 * s + x1 * c;
        }
    }
}

void unpack_conv_base(const f32* src, u32 taps, u32 hs, std::vector<f32>& s0, std::vector<f32>& s1) {
    s0.assign(static_cast<size_t>(taps) * hs, 0.0f);
    s1.assign(static_cast<size_t>(taps) * hs, 0.0f);
    for (u32 j = 0; j < taps; ++j) {
        for (u32 c = 0; c < hs; ++c) {
            s0[static_cast<size_t>(j) * hs + c] = src[static_cast<size_t>(0u * taps + j) * hs + c];
            s1[static_cast<size_t>(j) * hs + c] = src[static_cast<size_t>(1u * taps + j) * hs + c];
        }
    }
}

}  // namespace

// ============================================================================
// DFlash2FeatureCapture
// ============================================================================

void DFlash2FeatureCapture::configure(
    const std::array<u32, kNumTaps>& target_layers, u32 hidden_size, u32 max_block_m) {
    target_layers_ = target_layers;
    hidden_size_ = hidden_size;
    max_block_m_ = max_block_m;
    buffer_.assign(static_cast<size_t>(max_block_m_) * kNumTaps * hidden_size_, 0.0f);
    captured_mask_ = 0u;
    captured_block_m_ = 0u;
}

void DFlash2FeatureCapture::reset() {
    std::fill(buffer_.begin(), buffer_.end(), 0.0f);
    captured_mask_ = 0u;
    captured_block_m_ = 0u;
}

int DFlash2FeatureCapture::tap_index(u32 layer_idx) const noexcept {
    for (u32 i = 0; i < kNumTaps; ++i) {
        if (target_layers_[i] == layer_idx) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

Status DFlash2FeatureCapture::capture_layer(
    u32 layer_idx, const f32* src, u32 block_m, u32 hidden_size) {
    const int tidx = tap_index(layer_idx);
    if (tidx < 0) {
        return Status::ok();
    }
    if (!src || block_m == 0 || block_m > max_block_m_ || hidden_size != hidden_size_) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2FeatureCapture invalid args");
    }
    if (captured_mask_ != 0u && captured_block_m_ != block_m) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2FeatureCapture block_m mismatch");
    }
    captured_block_m_ = block_m;
    const size_t stride = static_cast<size_t>(kNumTaps) * hidden_size_;
    const size_t off = static_cast<size_t>(tidx) * hidden_size_;
    for (u32 m = 0; m < block_m; ++m) {
        std::memcpy(
            buffer_.data() + static_cast<size_t>(m) * stride + off,
            src + static_cast<size_t>(m) * hidden_size_,
            static_cast<size_t>(hidden_size_) * sizeof(f32));
    }
    captured_mask_ |= (1u << static_cast<u32>(tidx));
    return Status::ok();
}

// ============================================================================
// DFlash2Engine
// ============================================================================

Status DFlash2Engine::resolve_tensor(
    const std::string& name, DFlash2TensorRef& out, u64 expected_d0, u64 expected_d1) {
    const GgufTensorInfo* info = model_set_->find_tensor(name);
    if (info == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2 missing tensor: " + name);
    }
    if (info->n_dims == 0 || info->dims[0] != expected_d0) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2 dim0 mismatch: " + name);
    }
    if (expected_d1 > 0 && (info->n_dims < 2 || info->dims[1] != expected_d1)) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2 dim1 mismatch: " + name);
    }
    auto view_res = mapped_loader_->get_tensor_view(*info);
    if (!view_res.is_ok()) {
        return view_res.status();
    }
    out.data = view_res.value().data;
    out.type_id = static_cast<u32>(info->type);
    out.bytes = info->byte_size;
    out.dims.assign(info->dims.begin(), info->dims.begin() + info->n_dims);
    return Status::ok();
}

Status DFlash2Engine::load(const std::filesystem::path& gguf_path, u32 num_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    loaded_ = false;
    stats_ = {};

    auto ms_res = GgufModelSet::open({gguf_path});
    if (!ms_res.is_ok()) {
        return ms_res.status();
    }
    model_set_ = std::make_unique<GgufModelSet>(std::move(ms_res.value()));
    auto map_res = MappedModelLoader::open(*model_set_);
    if (!map_res.is_ok()) {
        return map_res.status();
    }
    mapped_loader_ = std::make_unique<MappedModelLoader>(std::move(map_res.value()));

    const u64 hs = cfg_.hidden_size;
    const u64 inter = cfg_.intermediate_size;
    const u64 kv_dim = static_cast<u64>(cfg_.num_kv_heads) * cfg_.head_dim;
    const u64 taps = cfg_.conv_kernel_size;
    const u64 num_groups = hs / cfg_.conv_group_size;
    const u64 conv_proj_out = 2ULL * taps * num_groups;  // 512

    Status st;
    if (!(st = resolve_tensor("enc.output_norm.weight", enc_output_norm_, hs)).is_ok()) return st;
    if (!(st = resolve_tensor("fc.weight", fc_weight_, 5ULL * hs, hs)).is_ok()) return st;
    if (!(st = resolve_tensor("output_norm.weight", output_norm_, hs)).is_ok()) return st;
    if (!(st = resolve_tensor("selector_hidden.weight", selector_hidden_, hs, cfg_.selector_rank)).is_ok()) return st;
    if (!(st = resolve_tensor("selector_predecessor.weight", selector_predecessor_, cfg_.selector_rank, cfg_.vocab_size)).is_ok()) return st;
    if (!(st = resolve_tensor("selector_successor.weight", selector_successor_, cfg_.selector_rank, cfg_.vocab_size)).is_ok()) return st;

    layers_.assign(cfg_.num_layers, DFlash2LayerRefs{});
    for (u32 l = 0; l < cfg_.num_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& lr = layers_[l];
        if (!(st = resolve_tensor(p + "attn_norm.weight", lr.attn_norm, hs)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_conv_base", lr.attn_conv_base, hs, taps)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_conv_proj.weight", lr.attn_conv_proj, hs, conv_proj_out)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_q.weight", lr.attn_q, hs, hs)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_k.weight", lr.attn_k, hs, kv_dim)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_v.weight", lr.attn_v, hs, kv_dim)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_q_norm.weight", lr.attn_q_norm, cfg_.head_dim)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_k_norm.weight", lr.attn_k_norm, cfg_.head_dim)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_output.weight", lr.attn_output, hs, hs)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_norm.weight", lr.ffn_norm, hs)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_conv_base", lr.ffn_conv_base, hs, taps)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_conv_proj.weight", lr.ffn_conv_proj, hs, conv_proj_out)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_gate.weight", lr.ffn_gate, hs, inter)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_up.weight", lr.ffn_up, hs, inter)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_down.weight", lr.ffn_down, inter, hs)).is_ok()) return st;

        // Pre-unpack conv_base once at load time.
        unpack_conv_base(
            reinterpret_cast<const f32*>(lr.attn_conv_base.data),
            static_cast<u32>(taps), static_cast<u32>(hs),
            lr.attn_base_s0, lr.attn_base_s1);
        unpack_conv_base(
            reinterpret_cast<const f32*>(lr.ffn_conv_base.data),
            static_cast<u32>(taps), static_cast<u32>(hs),
            lr.ffn_base_s0, lr.ffn_base_s1);
    }

    pool_ = std::make_unique<cpu::ThreadPool>(num_threads, true);
    const size_t kv_elems = static_cast<size_t>(cfg_.num_layers) * kKvCap * kv_dim;
    k_cache_.assign(kv_elems, 0.0f);
    v_cache_.assign(kv_elems, 0.0f);

    // Pre-allocate forward scratch buffers for max block_size (zero per-call heap allocations).
    const size_t bm = static_cast<size_t>(cfg_.block_size);
    residual_ws_.assign(bm * hs, 0.0f);
    x_norm_ws_.assign(bm * hs, 0.0f);
    x_conv_ws_.assign(bm * hs, 0.0f);
    conv_c_ws_.assign(bm * conv_proj_out, 0.0f);
    d1_ws_.assign(bm * taps * num_groups, 0.0f);
    q_ws_.assign(bm * hs, 0.0f);
    k_ws_.assign(bm * kv_dim, 0.0f);
    v_ws_.assign(bm * kv_dim, 0.0f);
    attn_ctx_ws_.assign(bm * hs, 0.0f);
    attn_scores_ws_.assign(kKvCap, 0.0f);
    sub_out_ws_.assign(bm * hs, 0.0f);
    gate_ws_.assign(bm * inter, 0.0f);
    up_ws_.assign(bm * inter, 0.0f);

    stats_.tensor_count = static_cast<u32>(model_set_->tensors().size());
    stats_.kv_bytes_per_token_bf16 = kv_bytes_per_token_bf16();
    stats_.load_ms = elapsed_ms(t0);
    loaded_ = true;
    return Status::ok();
}

void DFlash2Engine::reset_kv() {
    std::fill(k_cache_.begin(), k_cache_.end(), 0.0f);
    std::fill(v_cache_.begin(), v_cache_.end(), 0.0f);
    committed_ctx_len_ = 0u;
}

void DFlash2Engine::truncate_context_kv(u32 new_len) noexcept {
    committed_ctx_len_ = (std::min)(committed_ctx_len_, new_len);
}

Status DFlash2Engine::append_context_kv(const f32* hc_features, u32 num_tokens, u32 start_pos) {
    if (!loaded_) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2Engine not loaded");
    }
    if (num_tokens == 0u || !hc_features) {
        return Status::ok();
    }
    const u32 hs = cfg_.hidden_size;
    const u32 nkv = cfg_.num_kv_heads;
    const u32 hd = cfg_.head_dim;
    const u32 kv_dim = nkv * hd;
    const f32 eps = 1e-6f;
    const f32 rope_base = 10000000.0f;

    std::vector<f32> fc_out(static_cast<size_t>(num_tokens) * hs);
    std::vector<f32> ctx_norm(static_cast<size_t>(num_tokens) * hs);
    std::vector<f32> ctx_k(static_cast<size_t>(num_tokens) * kv_dim);
    std::vector<f32> ctx_v(static_cast<size_t>(num_tokens) * kv_dim);

    Status st = cpu::gemm_quant_avx2_ex(
        *pool_, fc_weight_.type_id, fc_weight_.data,
        hc_features, fc_out.data(), num_tokens, hs, 5ULL * hs, cpu::GemmConfig{});
    if (!st.is_ok()) return st;

    const f32* enc_nw = reinterpret_cast<const f32*>(enc_output_norm_.data);
    for (u32 m = 0; m < num_tokens; ++m) {
        cpu::rmsnorm_avx2(
            fc_out.data() + static_cast<size_t>(m) * hs,
            enc_nw,
            ctx_norm.data() + static_cast<size_t>(m) * hs,
            hs, eps);
    }

    for (u32 l = 0; l < cfg_.num_layers; ++l) {
        const auto& lr = layers_[l];
        const f32* k_nw = reinterpret_cast<const f32*>(lr.attn_k_norm.data);
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_k.type_id, lr.attn_k.data, ctx_norm.data(), ctx_k.data(), num_tokens, kv_dim, hs, cpu::GemmConfig{})).is_ok()) return st;
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_v.type_id, lr.attn_v.data, ctx_norm.data(), ctx_v.data(), num_tokens, kv_dim, hs, cpu::GemmConfig{})).is_ok()) return st;
        f32* l_kc = k_cache_.data() + static_cast<size_t>(l) * kKvCap * kv_dim;
        f32* l_vc = v_cache_.data() + static_cast<size_t>(l) * kKvCap * kv_dim;
        for (u32 m = 0; m < num_tokens; ++m) {
            const u32 pos = start_pos + m;
            f32* km = ctx_k.data() + static_cast<size_t>(m) * kv_dim;
            f32* vm = ctx_v.data() + static_cast<size_t>(m) * kv_dim;
            for (u32 h = 0; h < nkv; ++h) {
                cpu::rmsnorm_avx2(km + static_cast<size_t>(h) * hd, k_nw, km + static_cast<size_t>(h) * hd, hd, eps);
            }
            apply_neox_rope_inplace(km, nkv, hd, pos, rope_base);
            const u32 slot = pos % kKvCap;
            std::memcpy(l_kc + static_cast<size_t>(slot) * kv_dim, km, kv_dim * sizeof(f32));
            std::memcpy(l_vc + static_cast<size_t>(slot) * kv_dim, vm, kv_dim * sizeof(f32));
        }
    }

    committed_ctx_len_ = (std::max)(committed_ctx_len_, start_pos + num_tokens);
    return Status::ok();
}

Status DFlash2Engine::forward_block(
    const f32* hc_features,
    u32 block_m,
    u32 start_pos,
    f32* out_hidden,
    f32* out_selector_gate,
    const cpu::GemmConfig& ffn_cfg,
    const f32* input_embeds) {
    if (!loaded_) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2Engine not loaded");
    }
    if (block_m == 0 || block_m > cfg_.block_size || (!hc_features && !input_embeds) || !out_hidden || !out_selector_gate) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2Engine::forward_block invalid args");
    }

    const auto t_total = std::chrono::steady_clock::now();
    const u32 hs = cfg_.hidden_size;
    const u32 inter = cfg_.intermediate_size;
    const u32 nq = cfg_.num_q_heads;
    const u32 nkv = cfg_.num_kv_heads;
    const u32 hd = cfg_.head_dim;
    const u32 kv_dim = nkv * hd;
    const u32 num_groups = hs / cfg_.conv_group_size;  // 128
    const u32 taps = cfg_.conv_kernel_size;            // 2
    const u32 conv_nc = 2u * taps * num_groups;        // 512
    const f32 eps = 1e-6f;
    const f32 rope_base = 10000000.0f;
    const f32 attn_scale = 1.0f / std::sqrt(static_cast<f32>(hd));

    f32* residual = residual_ws_.data();
    f32* x_norm = x_norm_ws_.data();
    f32* x_conv = x_conv_ws_.data();
    f32* conv_c = conv_c_ws_.data();
    f32* d1 = d1_ws_.data();
    f32* q_buf = q_ws_.data();
    f32* k_buf = k_ws_.data();
    f32* v_buf = v_ws_.data();
    f32* attn_ctx = attn_ctx_ws_.data();
    f32* scores = attn_scores_ws_.data();
    f32* sub_out = sub_out_ws_.data();
    f32* gate_buf = gate_ws_.data();
    f32* up_buf = up_ws_.data();

    // 1. Target HC feature projection: fc [10240 -> 2048] + enc.output_norm
    // Campaign 025: When masked-input embeddings are provided and committed context KV is already
    // populated via append_context_kv(), skip re-projecting the anchor row if hc_features == nullptr.
    const auto t_fc = std::chrono::steady_clock::now();
    std::vector<f32> ctx_norm;
    if (input_embeds != nullptr) {
        if (hc_features != nullptr) {
            Status st = cpu::gemm_quant_avx2_ex(
                *pool_, fc_weight_.type_id, fc_weight_.data,
                hc_features, residual, 1u, hs, 5ULL * hs, cpu::GemmConfig{});
            if (!st.is_ok()) return st;
            const f32* enc_nw = reinterpret_cast<const f32*>(enc_output_norm_.data);
            cpu::rmsnorm_avx2(residual, enc_nw, x_norm, hs, eps);
            ctx_norm.assign(x_norm, x_norm + hs);
        }
        std::memcpy(residual, input_embeds, static_cast<size_t>(block_m) * hs * sizeof(f32));
    } else {
        Status st = cpu::gemm_quant_avx2_ex(
            *pool_, fc_weight_.type_id, fc_weight_.data,
            hc_features, residual, block_m, hs, 5ULL * hs, cpu::GemmConfig{});
        if (!st.is_ok()) return st;
        const f32* enc_nw = reinterpret_cast<const f32*>(enc_output_norm_.data);
        for (u32 m = 0; m < block_m; ++m) {
            cpu::rmsnorm_avx2(residual + static_cast<size_t>(m) * hs, enc_nw, x_norm + static_cast<size_t>(m) * hs, hs, eps);
        }
    }
    stats_.fc_ms = elapsed_ms(t_fc);
    Status st = Status::ok();

    f64 conv_ms = 0.0, attn_ms = 0.0, ffn_ms = 0.0;

    // 2. Five causal sliding-window GQA layers with two-sided block-local dynamic conv
    for (u32 l = 0; l < cfg_.num_layers; ++l) {
        const auto& lr = layers_[l];
        const f32* a_nw = reinterpret_cast<const f32*>(lr.attn_norm.data);
        const f32* f_nw = reinterpret_cast<const f32*>(lr.ffn_norm.data);
        const f32* q_nw = reinterpret_cast<const f32*>(lr.attn_q_norm.data);
        const f32* k_nw = reinterpret_cast<const f32*>(lr.attn_k_norm.data);

        const auto tc0 = std::chrono::steady_clock::now();
        for (u32 m = 0; m < block_m; ++m) {
            cpu::rmsnorm_avx2(residual + static_cast<size_t>(m) * hs, a_nw, x_norm + static_cast<size_t>(m) * hs, hs, eps);
        }
        st = cpu::gemm_quant_avx2_ex(
            *pool_, lr.attn_conv_proj.type_id, lr.attn_conv_proj.data,
            x_norm, conv_c, block_m, conv_nc, hs, cpu::GemmConfig{});
        if (!st.is_ok()) return st;
        st = conv_prepare_block_avx2(
            conv_c, x_norm, lr.attn_base_s0.data(), x_conv, d1,
            block_m, cfg_.block_size, hs, num_groups, taps);
        if (!st.is_ok()) return st;
        conv_ms += elapsed_ms(tc0);

        // Causal GQA attention
        const auto ta0 = std::chrono::steady_clock::now();
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_q.type_id, lr.attn_q.data, x_conv, q_buf, block_m, hs, hs, cpu::GemmConfig{})).is_ok()) return st;
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_k.type_id, lr.attn_k.data, x_conv, k_buf, block_m, kv_dim, hs, cpu::GemmConfig{})).is_ok()) return st;
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_v.type_id, lr.attn_v.data, x_conv, v_buf, block_m, kv_dim, hs, cpu::GemmConfig{})).is_ok()) return st;

        f32* l_kc = k_cache_.data() + static_cast<size_t>(l) * kKvCap * kv_dim;
        f32* l_vc = v_cache_.data() + static_cast<size_t>(l) * kKvCap * kv_dim;
        // Campaign 024: Write target context KV at anchor slot when masked-input mode is active.
        if (input_embeds != nullptr && !ctx_norm.empty()) {
            f32 ctx_k[256];  // kv_dim == 2 * 128 == 256
            f32 ctx_v[256];
            if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_k.type_id, lr.attn_k.data, ctx_norm.data(), ctx_k, 1u, kv_dim, hs, cpu::GemmConfig{})).is_ok()) return st;
            if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_v.type_id, lr.attn_v.data, ctx_norm.data(), ctx_v, 1u, kv_dim, hs, cpu::GemmConfig{})).is_ok()) return st;
            for (u32 h = 0; h < nkv; ++h) cpu::rmsnorm_avx2(ctx_k + static_cast<size_t>(h) * hd, k_nw, ctx_k + static_cast<size_t>(h) * hd, hd, eps);
            apply_neox_rope_inplace(ctx_k, nkv, hd, start_pos, rope_base);
            const u32 ctx_slot = start_pos % kKvCap;
            std::memcpy(l_kc + static_cast<size_t>(ctx_slot) * kv_dim, ctx_k, kv_dim * sizeof(f32));
            std::memcpy(l_vc + static_cast<size_t>(ctx_slot) * kv_dim, ctx_v, kv_dim * sizeof(f32));
        }
        const u32 kv_pos_off = (input_embeds != nullptr) ? 1u : 0u;
        for (u32 m = 0; m < block_m; ++m) {
            const u32 pos = start_pos + kv_pos_off + m;
            f32* qm = q_buf + static_cast<size_t>(m) * hs;
            f32* km = k_buf + static_cast<size_t>(m) * kv_dim;
            f32* vm = v_buf + static_cast<size_t>(m) * kv_dim;
            for (u32 h = 0; h < nq; ++h) cpu::rmsnorm_avx2(qm + static_cast<size_t>(h) * hd, q_nw, qm + static_cast<size_t>(h) * hd, hd, eps);
            for (u32 h = 0; h < nkv; ++h) cpu::rmsnorm_avx2(km + static_cast<size_t>(h) * hd, k_nw, km + static_cast<size_t>(h) * hd, hd, eps);
            apply_neox_rope_inplace(qm, nq, hd, pos, rope_base);
            apply_neox_rope_inplace(km, nkv, hd, pos, rope_base);
            const u32 slot = pos % kKvCap;
            std::memcpy(l_kc + static_cast<size_t>(slot) * kv_dim, km, kv_dim * sizeof(f32));
            std::memcpy(l_vc + static_cast<size_t>(slot) * kv_dim, vm, kv_dim * sizeof(f32));
        }

        const u32 q_per_kv = nq / nkv;
        for (u32 m = 0; m < block_m; ++m) {
            const u32 cur_pos = start_pos + kv_pos_off + m;
            const u32 win_start = (cur_pos + 1u > kKvCap) ? (cur_pos + 1u - kKvCap) : 0u;
            const u32 win_len = cur_pos + 1u - win_start;
            for (u32 qh = 0; qh < nq; ++qh) {
                const u32 kvh = qh / q_per_kv;
                const f32* qp = q_buf + static_cast<size_t>(m) * hs + static_cast<size_t>(qh) * hd;
                f32 max_s = -1e30f;
                for (u32 i = 0; i < win_len; ++i) {
                    const u32 slot = (win_start + i) % kKvCap;
                    const f32* kp = l_kc + static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * hd;
                    f32 dot = 0.0f;
                    for (u32 d = 0; d < hd; ++d) dot += qp[d] * kp[d];
                    const f32 sc = dot * attn_scale;
                    scores[i] = sc;
                    if (sc > max_s) max_s = sc;
                }
                f32 denom = 0.0f;
                for (u32 i = 0; i < win_len; ++i) {
                    scores[i] = std::exp(scores[i] - max_s);
                    denom += scores[i];
                }
                const f32 inv_d = 1.0f / denom;
                f32* op = attn_ctx + static_cast<size_t>(m) * hs + static_cast<size_t>(qh) * hd;
                std::memset(op, 0, hd * sizeof(f32));
                for (u32 i = 0; i < win_len; ++i) {
                    const f32 p = scores[i] * inv_d;
                    const u32 slot = (win_start + i) % kKvCap;
                    const f32* vp = l_vc + static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * hd;
                    for (u32 d = 0; d < hd; ++d) op[d] += p * vp[d];
                }
            }
        }
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_output.type_id, lr.attn_output.data, attn_ctx, sub_out, block_m, hs, hs, cpu::GemmConfig{})).is_ok()) return st;
        attn_ms += elapsed_ms(ta0);

        const auto tc1 = std::chrono::steady_clock::now();
        st = conv_finish_add_rmsnorm_block(
            sub_out, d1, lr.attn_base_s1.data(), residual, f_nw, eps,
            x_norm, residual, block_m, cfg_.block_size, hs, num_groups, taps);
        if (!st.is_ok()) return st;

        st = cpu::gemm_quant_avx2_ex(
            *pool_, lr.ffn_conv_proj.type_id, lr.ffn_conv_proj.data,
            x_norm, conv_c, block_m, conv_nc, hs, cpu::GemmConfig{});
        if (!st.is_ok()) return st;
        st = conv_prepare_block_avx2(
            conv_c, x_norm, lr.ffn_base_s0.data(), x_conv, d1,
            block_m, cfg_.block_size, hs, num_groups, taps);
        if (!st.is_ok()) return st;
        conv_ms += elapsed_ms(tc1);

        const auto tf0 = std::chrono::steady_clock::now();
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.ffn_gate.type_id, lr.ffn_gate.data, x_conv, gate_buf, block_m, inter, hs, ffn_cfg)).is_ok()) return st;
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.ffn_up.type_id, lr.ffn_up.data, x_conv, up_buf, block_m, inter, hs, ffn_cfg)).is_ok()) return st;
        cpu::swiglu_avx2(gate_buf, up_buf, gate_buf, static_cast<u64>(block_m) * inter);
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.ffn_down.type_id, lr.ffn_down.data, gate_buf, sub_out, block_m, hs, inter, ffn_cfg)).is_ok()) return st;
        ffn_ms += elapsed_ms(tf0);

        const auto tc2 = std::chrono::steady_clock::now();
        const f32* next_nw = (l + 1u < cfg_.num_layers)
            ? reinterpret_cast<const f32*>(layers_[l + 1u].attn_norm.data)
            : reinterpret_cast<const f32*>(output_norm_.data);
        st = conv_finish_add_rmsnorm_block(
            sub_out, d1, lr.ffn_base_s1.data(), residual, next_nw, eps,
            out_hidden, residual, block_m, cfg_.block_size, hs, num_groups, taps);
        if (!st.is_ok()) return st;
        conv_ms += elapsed_ms(tc2);
    }

    // 3. Selector hidden projection [2048 -> 256]
    const auto ts0 = std::chrono::steady_clock::now();
    st = cpu::gemm_quant_avx2_ex(
        *pool_, selector_hidden_.type_id, selector_hidden_.data,
        out_hidden, out_selector_gate, block_m, cfg_.selector_rank, hs, cpu::GemmConfig{});
    if (!st.is_ok()) return st;
    stats_.selector_hid_ms = elapsed_ms(ts0);
    stats_.conv_ms = conv_ms;
    stats_.attn_ms = attn_ms;
    stats_.ffn_ms = ffn_ms;
    stats_.total_draft_ms = elapsed_ms(t_total);
    return Status::ok();
}

Status DFlash2Engine::gather_selector_row(const DFlash2TensorRef& ref, u32 token_id, f32* out_vec) const {
    if (!loaded_ || !ref.data || !out_vec) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2Engine::gather_selector_row invalid state");
    }
    if (token_id >= cfg_.vocab_size) {
        return Status::error(StatusCode::BoundsError, "DFlash2 selector token_id out of range");
    }
    const u64 row_bytes = ref.bytes / cfg_.vocab_size;
    const u8* row_ptr = ref.data + static_cast<size_t>(token_id) * static_cast<size_t>(row_bytes);
    return dequantize_row_to_f32(
        static_cast<GGMLType>(ref.type_id), row_ptr, out_vec, cfg_.selector_rank);
}

Status DFlash2Engine::gather_selector_predecessor(u32 token_id, f32* out_vec) const {
    return gather_selector_row(selector_predecessor_, token_id, out_vec);
}

Status DFlash2Engine::gather_selector_successor(u32 token_id, f32* out_vec) const {
    return gather_selector_row(selector_successor_, token_id, out_vec);
}

Status DFlash2Engine::run_selector_block(
    u32 anchor_id,
    u32 num_proposals,
    u32 top_k,
    const u32* cand_ids,
    const f32* unary_logits,
    const f32* hidden_proj,
    bool use_avx2,
    u32* out_path,
    u32* out_indices) {
    if (!loaded_ || !cand_ids || !unary_logits || !hidden_proj || !out_path) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2Engine::run_selector_block invalid args");
    }
    if (num_proposals == 0 || top_k == 0) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2Engine::run_selector_block zero dim");
    }

    const auto tg0 = std::chrono::steady_clock::now();
    const u32 rank = cfg_.selector_rank;
    const size_t total_cands = static_cast<size_t>(num_proposals) * top_k;

    std::vector<f32> anchor_pred(rank, 0.0f);
    std::vector<f32> pred_vecs(total_cands * rank, 0.0f);
    std::vector<f32> succ_vecs(total_cands * rank, 0.0f);
    std::vector<f32> masked_unary(total_cands, 0.0f);

    Status st = gather_selector_predecessor(anchor_id, anchor_pred.data());
    if (!st.is_ok()) return st;

    for (size_t i = 0; i < total_cands; ++i) {
        const u32 tid = cand_ids[i];
        // Validate candidate bounds and explicitly mask DFlash2 <|MASK|> token (248077).
        if (tid >= cfg_.vocab_size) {
            return Status::error(StatusCode::BoundsError, "DFlash2 candidate token_id out of vocab bounds");
        }
        masked_unary[i] = (tid == cfg_.mask_token_id) ? -1e30f : unary_logits[i];
        st = gather_selector_predecessor(tid, pred_vecs.data() + i * rank);
        if (!st.is_ok()) return st;
        st = gather_selector_successor(tid, succ_vecs.data() + i * rank);
        if (!st.is_ok()) return st;
    }
    stats_.selector_gather_ms = elapsed_ms(tg0);

    const auto tw0 = std::chrono::steady_clock::now();
    st = selector_greedy_walk(
        num_proposals, top_k, rank, cand_ids, masked_unary.data(),
        anchor_pred.data(), pred_vecs.data(), succ_vecs.data(),
        hidden_proj, use_avx2, out_path, out_indices);
    stats_.selector_walk_ms = elapsed_ms(tw0);
    return st;
}

}  // namespace wininfer::dflash2
