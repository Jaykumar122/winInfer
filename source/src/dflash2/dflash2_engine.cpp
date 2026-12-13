// WinInfer Campaign 020: Isolated DFlash2 5-Layer Draft Engine Implementation

#include "wininfer/dflash2/dflash2_engine.hpp"
#include "wininfer/cpu/ops_avx2.hpp"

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

}  // namespace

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
    const u64 conv_proj_out = 2ULL * cfg_.conv_kernel_size * (hs / cfg_.conv_group_size);  // 512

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
        if (!(st = resolve_tensor(p + "attn_conv_base", lr.attn_conv_base, hs, cfg_.conv_kernel_size)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_conv_proj.weight", lr.attn_conv_proj, hs, conv_proj_out)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_q.weight", lr.attn_q, hs, hs)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_k.weight", lr.attn_k, hs, kv_dim)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_v.weight", lr.attn_v, hs, kv_dim)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_q_norm.weight", lr.attn_q_norm, cfg_.head_dim)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_k_norm.weight", lr.attn_k_norm, cfg_.head_dim)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "attn_output.weight", lr.attn_output, hs, hs)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_norm.weight", lr.ffn_norm, hs)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_conv_base", lr.ffn_conv_base, hs, cfg_.conv_kernel_size)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_conv_proj.weight", lr.ffn_conv_proj, hs, conv_proj_out)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_gate.weight", lr.ffn_gate, hs, inter)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_up.weight", lr.ffn_up, hs, inter)).is_ok()) return st;
        if (!(st = resolve_tensor(p + "ffn_down.weight", lr.ffn_down, inter, hs)).is_ok()) return st;
    }

    pool_ = std::make_unique<cpu::ThreadPool>(num_threads, true);
    const size_t kv_elems = static_cast<size_t>(cfg_.num_layers) * kKvCap * kv_dim;
    k_cache_.assign(kv_elems, 0.0f);
    v_cache_.assign(kv_elems, 0.0f);

    stats_.tensor_count = static_cast<u32>(model_set_->tensors().size());
    stats_.kv_bytes_per_token_bf16 = kv_bytes_per_token_bf16();
    stats_.load_ms = elapsed_ms(t0);
    loaded_ = true;
    return Status::ok();
}

void DFlash2Engine::reset_kv() {
    std::fill(k_cache_.begin(), k_cache_.end(), 0.0f);
    std::fill(v_cache_.begin(), v_cache_.end(), 0.0f);
}

Status DFlash2Engine::forward_block(
    const f32* hc_features,
    u32 block_m,
    u32 start_pos,
    f32* out_hidden,
    f32* out_selector_gate) {
    if (!loaded_) {
        return Status::error(StatusCode::InvalidArgument, "DFlash2Engine not loaded");
    }
    if (block_m == 0 || block_m > cfg_.block_size || !hc_features || !out_hidden || !out_selector_gate) {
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

    std::vector<f32> residual(static_cast<size_t>(block_m) * hs);
    std::vector<f32> x_norm(static_cast<size_t>(block_m) * hs);
    std::vector<f32> x_conv(static_cast<size_t>(block_m) * hs);
    std::vector<f32> conv_c(static_cast<size_t>(block_m) * conv_nc);
    std::vector<f32> d1(static_cast<size_t>(block_m) * taps * num_groups);
    std::vector<f32> q_buf(static_cast<size_t>(block_m) * hs);
    std::vector<f32> k_buf(static_cast<size_t>(block_m) * kv_dim);
    std::vector<f32> v_buf(static_cast<size_t>(block_m) * kv_dim);
    std::vector<f32> attn_ctx(static_cast<size_t>(block_m) * hs);
    std::vector<f32> sub_out(static_cast<size_t>(block_m) * hs);
    std::vector<f32> gate_buf(static_cast<size_t>(block_m) * inter);
    std::vector<f32> up_buf(static_cast<size_t>(block_m) * inter);
    std::vector<f32> base_s0(static_cast<size_t>(taps) * hs);
    std::vector<f32> base_s1(static_cast<size_t>(taps) * hs);

    // 1. Target HC feature projection: fc [10240 -> 2048] + enc.output_norm
    const auto t_fc = std::chrono::steady_clock::now();
    Status st = cpu::gemm_quant_avx2_ex(
        *pool_, fc_weight_.type_id, fc_weight_.data,
        hc_features, residual.data(), block_m, hs, 5ULL * hs, cpu::GemmConfig{});
    if (!st.is_ok()) return st;
    const f32* enc_nw = reinterpret_cast<const f32*>(enc_output_norm_.data);
    for (u32 m = 0; m < block_m; ++m) {
        cpu::rmsnorm_avx2(residual.data() + m * hs, enc_nw, x_norm.data() + m * hs, hs, eps);
    }
    stats_.fc_ms = elapsed_ms(t_fc);

    f64 conv_ms = 0.0, attn_ms = 0.0, ffn_ms = 0.0;

    // 2. Five causal sliding-window GQA layers with two-sided block-local dynamic conv
    for (u32 l = 0; l < cfg_.num_layers; ++l) {
        const auto& lr = layers_[l];
        const f32* a_nw = reinterpret_cast<const f32*>(lr.attn_norm.data);
        const f32* f_nw = reinterpret_cast<const f32*>(lr.ffn_norm.data);
        const f32* a_cb = reinterpret_cast<const f32*>(lr.attn_conv_base.data);
        const f32* f_cb = reinterpret_cast<const f32*>(lr.ffn_conv_base.data);
        const f32* q_nw = reinterpret_cast<const f32*>(lr.attn_q_norm.data);
        const f32* k_nw = reinterpret_cast<const f32*>(lr.attn_k_norm.data);

        // Unpack [2048, 2, 2] GGUF conv_base -> side0[taps, hs] and side1[taps, hs]
        for (u32 j = 0; j < taps; ++j) {
            for (u32 c = 0; c < hs; ++c) {
                base_s0[j * hs + c] = a_cb[(0u * taps + j) * hs + c];
                base_s1[j * hs + c] = a_cb[(1u * taps + j) * hs + c];
            }
        }

        const auto tc0 = std::chrono::steady_clock::now();
        for (u32 m = 0; m < block_m; ++m) {
            cpu::rmsnorm_avx2(residual.data() + m * hs, a_nw, x_norm.data() + m * hs, hs, eps);
        }
        st = cpu::gemm_quant_avx2_ex(
            *pool_, lr.attn_conv_proj.type_id, lr.attn_conv_proj.data,
            x_norm.data(), conv_c.data(), block_m, conv_nc, hs, cpu::GemmConfig{});
        if (!st.is_ok()) return st;
        st = conv_prepare_block_avx2(
            conv_c.data(), x_norm.data(), base_s0.data(), x_conv.data(), d1.data(),
            block_m, cfg_.block_size, hs, num_groups, taps);
        if (!st.is_ok()) return st;
        conv_ms += elapsed_ms(tc0);

        // Causal GQA attention
        const auto ta0 = std::chrono::steady_clock::now();
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_q.type_id, lr.attn_q.data, x_conv.data(), q_buf.data(), block_m, hs, hs, cpu::GemmConfig{})).is_ok()) return st;
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_k.type_id, lr.attn_k.data, x_conv.data(), k_buf.data(), block_m, kv_dim, hs, cpu::GemmConfig{})).is_ok()) return st;
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_v.type_id, lr.attn_v.data, x_conv.data(), v_buf.data(), block_m, kv_dim, hs, cpu::GemmConfig{})).is_ok()) return st;

        f32* l_kc = k_cache_.data() + static_cast<size_t>(l) * kKvCap * kv_dim;
        f32* l_vc = v_cache_.data() + static_cast<size_t>(l) * kKvCap * kv_dim;
        for (u32 m = 0; m < block_m; ++m) {
            const u32 pos = start_pos + m;
            f32* qm = q_buf.data() + m * hs;
            f32* km = k_buf.data() + m * kv_dim;
            f32* vm = v_buf.data() + m * kv_dim;
            for (u32 h = 0; h < nq; ++h) cpu::rmsnorm_avx2(qm + h * hd, q_nw, qm + h * hd, hd, eps);
            for (u32 h = 0; h < nkv; ++h) cpu::rmsnorm_avx2(km + h * hd, k_nw, km + h * hd, hd, eps);
            apply_neox_rope_inplace(qm, nq, hd, pos, rope_base);
            apply_neox_rope_inplace(km, nkv, hd, pos, rope_base);
            const u32 slot = pos % kKvCap;
            std::memcpy(l_kc + static_cast<size_t>(slot) * kv_dim, km, kv_dim * sizeof(f32));
            std::memcpy(l_vc + static_cast<size_t>(slot) * kv_dim, vm, kv_dim * sizeof(f32));
        }

        const u32 q_per_kv = nq / nkv;
        std::vector<f32> scores(kKvCap);
        for (u32 m = 0; m < block_m; ++m) {
            const u32 cur_pos = start_pos + m;
            const u32 win_start = (cur_pos + 1u > kKvCap) ? (cur_pos + 1u - kKvCap) : 0u;
            const u32 win_len = cur_pos + 1u - win_start;
            for (u32 qh = 0; qh < nq; ++qh) {
                const u32 kvh = qh / q_per_kv;
                const f32* qp = q_buf.data() + m * hs + qh * hd;
                f32 max_s = -1e30f;
                for (u32 i = 0; i < win_len; ++i) {
                    const u32 slot = (win_start + i) % kKvCap;
                    const f32* kp = l_kc + static_cast<size_t>(slot) * kv_dim + kvh * hd;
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
                f32* op = attn_ctx.data() + m * hs + qh * hd;
                std::memset(op, 0, hd * sizeof(f32));
                for (u32 i = 0; i < win_len; ++i) {
                    const f32 p = scores[i] * inv_d;
                    const u32 slot = (win_start + i) % kKvCap;
                    const f32* vp = l_vc + static_cast<size_t>(slot) * kv_dim + kvh * hd;
                    for (u32 d = 0; d < hd; ++d) op[d] += p * vp[d];
                }
            }
        }
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.attn_output.type_id, lr.attn_output.data, attn_ctx.data(), sub_out.data(), block_m, hs, hs, cpu::GemmConfig{})).is_ok()) return st;
        attn_ms += elapsed_ms(ta0);

        const auto tc1 = std::chrono::steady_clock::now();
        st = conv_finish_add_rmsnorm_block(
            sub_out.data(), d1.data(), base_s1.data(), residual.data(), f_nw, eps,
            x_norm.data(), residual.data(), block_m, cfg_.block_size, hs, num_groups, taps);
        if (!st.is_ok()) return st;

        for (u32 j = 0; j < taps; ++j) {
            for (u32 c = 0; c < hs; ++c) {
                base_s0[j * hs + c] = f_cb[(0u * taps + j) * hs + c];
                base_s1[j * hs + c] = f_cb[(1u * taps + j) * hs + c];
            }
        }
        st = cpu::gemm_quant_avx2_ex(
            *pool_, lr.ffn_conv_proj.type_id, lr.ffn_conv_proj.data,
            x_norm.data(), conv_c.data(), block_m, conv_nc, hs, cpu::GemmConfig{});
        if (!st.is_ok()) return st;
        st = conv_prepare_block_avx2(
            conv_c.data(), x_norm.data(), base_s0.data(), x_conv.data(), d1.data(),
            block_m, cfg_.block_size, hs, num_groups, taps);
        if (!st.is_ok()) return st;
        conv_ms += elapsed_ms(tc1);

        const auto tf0 = std::chrono::steady_clock::now();
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.ffn_gate.type_id, lr.ffn_gate.data, x_conv.data(), gate_buf.data(), block_m, inter, hs, cpu::GemmConfig{})).is_ok()) return st;
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.ffn_up.type_id, lr.ffn_up.data, x_conv.data(), up_buf.data(), block_m, inter, hs, cpu::GemmConfig{})).is_ok()) return st;
        cpu::swiglu_avx2(gate_buf.data(), up_buf.data(), gate_buf.data(), static_cast<u64>(block_m) * inter);
        if (!(st = cpu::gemm_quant_avx2_ex(*pool_, lr.ffn_down.type_id, lr.ffn_down.data, gate_buf.data(), sub_out.data(), block_m, hs, inter, cpu::GemmConfig{})).is_ok()) return st;
        ffn_ms += elapsed_ms(tf0);

        const auto tc2 = std::chrono::steady_clock::now();
        const f32* next_nw = (l + 1u < cfg_.num_layers)
            ? reinterpret_cast<const f32*>(layers_[l + 1u].attn_norm.data)
            : reinterpret_cast<const f32*>(output_norm_.data);
        st = conv_finish_add_rmsnorm_block(
            sub_out.data(), d1.data(), base_s1.data(), residual.data(), next_nw, eps,
            out_hidden, residual.data(), block_m, cfg_.block_size, hs, num_groups, taps);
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

}  // namespace wininfer::dflash2
