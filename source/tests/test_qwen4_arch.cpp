// Owner: Agent D (Qwen4 Architecture and MoE)

#include "test_assert.hpp"
#include "wininfer/attention/qwen_sparse_attn.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/cuda/cuda_backend.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/kv/kv_hierarchy.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/moe/moe_router.hpp"
#include "wininfer/qwen4/qwen4_config.hpp"
#include "wininfer/recurrent/gated_deltanet.hpp"
#include "wininfer/sampler/sampler.hpp"
#include "wininfer/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

void test_qwen4_config() {
    using namespace wininfer::qwen4;

    const Qwen4Config cfg = Qwen4Config::default_35b_a3b();
    WININFER_CHECK(cfg.validate().is_ok());

    WININFER_CHECK(cfg.hidden_size == 2048);
    WININFER_CHECK(cfg.num_hidden_layers == 40);
    WININFER_CHECK(cfg.full_attention_interval == 4);
    WININFER_CHECK(cfg.num_attention_heads == 16);
    WININFER_CHECK(cfg.num_key_value_heads == 2);
    WININFER_CHECK(cfg.head_dim == 256);
    WININFER_CHECK(cfg.rot_dim() == 64);
    WININFER_CHECK(cfg.rope_theta == 10000000.0f);
    WININFER_CHECK(cfg.indexer_n_heads == 4);
    WININFER_CHECK(cfg.indexer_kv_heads == 1);
    WININFER_CHECK(cfg.indexer_head_dim == 128);
    WININFER_CHECK(cfg.indexer_budget == 2048);
    WININFER_CHECK(cfg.linear_num_key_heads == 16);
    WININFER_CHECK(cfg.linear_num_value_heads == 32);
    WININFER_CHECK(cfg.linear_key_head_dim == 128);
    WININFER_CHECK(cfg.linear_value_head_dim == 128);
    WININFER_CHECK(cfg.linear_conv_kernel_dim == 4);
    WININFER_CHECK(cfg.num_experts == 256);
    WININFER_CHECK(cfg.num_experts_per_tok == 8);
    WININFER_CHECK(cfg.moe_intermediate_size == 512);
    WININFER_CHECK(cfg.shared_expert_intermediate_size == 512);
    WININFER_CHECK(cfg.hc_count == 4);
    WININFER_CHECK(cfg.hc_lowrank == 256);
    WININFER_CHECK(cfg.ple_embed_dim == 128);
    WININFER_CHECK(cfg.has_ple_layer(1));
    WININFER_CHECK(!cfg.has_ple_layer(0));
    WININFER_CHECK(cfg.ngram_size == 3);
    WININFER_CHECK(cfg.ngram_vocab_size_base == 10000000ULL);
    WININFER_CHECK(cfg.heads_per_ngram == 8);
    WININFER_CHECK(cfg.vocab_size == 248320);

    WININFER_CHECK(cfg.count_linear_attention_layers() == 30);
    WININFER_CHECK(cfg.count_full_attention_layers() == 10);
    WININFER_CHECK(!cfg.is_full_attention_layer(0));
    WININFER_CHECK(!cfg.is_full_attention_layer(2));
    WININFER_CHECK(cfg.is_full_attention_layer(3));
    WININFER_CHECK(cfg.is_full_attention_layer(39));

    WININFER_CHECK(Qwen4TensorResolver::tensor_name(3, LayerRole::AttnQ) == "blk.3.attn_q.weight");
    WININFER_CHECK(Qwen4TensorResolver::tensor_name(0, LayerRole::FfnGateExps) == "blk.0.ffn_gate_exps.weight");
}

void test_moe_router_and_layer() {
    using namespace wininfer;
    using namespace wininfer::moe;

    // 1. Test select_top_k_experts
    const f32 logits[6] = {0.1f, 3.0f, -1.0f, 2.0f, 0.5f, 4.0f};
    u32 indices[3]{};
    f32 weights[3]{};

    Status st = select_top_k_experts(logits, 6, 3, true, indices, weights);
    WININFER_CHECK(st.is_ok());
    WININFER_CHECK(indices[0] == 5);
    WININFER_CHECK(indices[1] == 1);
    WININFER_CHECK(indices[2] == 3);

    const f32 weight_sum = weights[0] + weights[1] + weights[2];
    WININFER_CHECK(std::fabs(weight_sum - 1.0f) < 1e-5f);
    WININFER_CHECK(weights[0] > weights[1] && weights[1] > weights[2]);

    // 2. Test run_moe_layer with synthetic F32 weights
    cpu::ThreadPool pool(1);
    const u32 num_experts = 4;
    const u32 top_k = 2;
    const u32 hidden = 4;
    const u32 inter = 4;

    // Router favours experts 2 and 0
    std::vector<f32> router_w(num_experts * hidden, 0.0f);
    router_w[2 * hidden + 0] = 5.0f;
    router_w[0 * hidden + 0] = 2.0f;

    std::vector<f32> gate_exps(num_experts * inter * hidden, 0.25f);
    std::vector<f32> up_exps(num_experts * inter * hidden, 0.5f);
    std::vector<f32> down_exps(num_experts * hidden * inter, 0.5f);

    std::vector<f32> sh_gate(inter * hidden, 0.1f);
    std::vector<f32> sh_up(inter * hidden, 0.2f);
    std::vector<f32> sh_down(hidden * inter, 0.3f);
    std::vector<f32> sh_out_gate(hidden, 0.5f);

    MoeLayerWeights mw;
    mw.num_experts = num_experts;
    mw.top_k = top_k;
    mw.hidden_size = hidden;
    mw.moe_intermediate_size = inter;
    mw.shared_intermediate_size = inter;
    mw.norm_topk_prob = true;
    mw.router_weight = reinterpret_cast<const u8*>(router_w.data());
    mw.router_ggml_type = 0;  // F32
    mw.gate_exps_data = reinterpret_cast<const u8*>(gate_exps.data());
    mw.gate_exps_type = 0;
    mw.up_exps_data = reinterpret_cast<const u8*>(up_exps.data());
    mw.up_exps_type = 0;
    mw.down_exps_data = reinterpret_cast<const u8*>(down_exps.data());
    mw.down_exps_type = 0;
    mw.shared_gate_data = reinterpret_cast<const u8*>(sh_gate.data());
    mw.shared_gate_type = 0;
    mw.shared_up_data = reinterpret_cast<const u8*>(sh_up.data());
    mw.shared_up_type = 0;
    mw.shared_down_data = reinterpret_cast<const u8*>(sh_down.data());
    mw.shared_down_type = 0;
    mw.shared_out_gate_data = reinterpret_cast<const u8*>(sh_out_gate.data());
    mw.shared_out_gate_type = 0;

    const std::vector<f32> input{1.0f, 0.5f, -0.5f, 1.0f};
    std::vector<f32> output(hidden, 0.0f);
    MoeWorkspace ws;

    st = run_moe_layer(pool, mw, input.data(), output.data(), &ws);
    WININFER_CHECK(st.is_ok());
    for (f32 val : output) {
        WININFER_CHECK(std::isfinite(val));
        WININFER_CHECK(val > 0.0f);
    }
}

void test_deltanet_step() {
    using namespace wininfer;
    using namespace wininfer::recurrent;

    const u32 n_k_heads = 2;
    const u32 n_v_heads = 4;
    const u32 k_dim = 4;
    const u32 v_dim = 4;
    const u32 conv_k = 4;

    DeltaNetLayerState state;
    WININFER_CHECK(state.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());

    const u32 conv_dim = 2u * n_k_heads * k_dim + n_v_heads * v_dim;
    const u32 val_dim = n_v_heads * v_dim;

    std::vector<f32> conv_w(conv_dim * conv_k, 0.25f);
    std::vector<f32> a_log(n_v_heads, -1.0f);
    std::vector<f32> dt_bias(n_v_heads, 0.1f);
    std::vector<f32> norm_w(v_dim, 1.0f);

    DeltaNetParams params;
    params.num_key_heads = n_k_heads;
    params.num_value_heads = n_v_heads;
    params.key_head_dim = k_dim;
    params.value_head_dim = v_dim;
    params.conv_kernel_dim = conv_k;
    params.rms_norm_eps = 1e-6f;
    params.conv1d_weight = conv_w.data();
    params.a_log = a_log.data();
    params.dt_bias = dt_bias.data();
    params.norm_weight = norm_w.data();

    std::vector<f32> qkv(conv_dim, 0.5f);
    std::vector<f32> alpha(n_v_heads, 0.2f);
    std::vector<f32> beta(n_v_heads, 0.5f);
    std::vector<f32> z_gate(val_dim, 1.0f);
    std::vector<f32> out1(val_dim, 0.0f);
    std::vector<f32> out2(val_dim, 0.0f);

    WININFER_CHECK(deltanet_step(state, params, qkv.data(), alpha.data(), beta.data(), z_gate.data(), out1.data()).is_ok());
    WININFER_CHECK(state.step_count == 1);

    f32 state_norm = 0.0f;
    for (f32 s : state.recurrent_state) {
        WININFER_CHECK(std::isfinite(s));
        state_norm += std::fabs(s);
    }
    WININFER_CHECK(state_norm > 0.0f);

    for (f32 v : out1) {
        WININFER_CHECK(std::isfinite(v));
    }

    // Second step should produce different output because conv buffer and recurrent state updated
    WININFER_CHECK(deltanet_step(state, params, qkv.data(), alpha.data(), beta.data(), z_gate.data(), out2.data()).is_ok());
    WININFER_CHECK(state.step_count == 2);

    f32 diff = 0.0f;
    for (u32 i = 0; i < val_dim; ++i) {
        WININFER_CHECK(std::isfinite(out2[i]));
        diff += std::fabs(out2[i] - out1[i]);
    }
    WININFER_CHECK(diff > 1e-5f);

    // Regression: cyclic head tiling (hv % n_k_heads): when n_k_heads=2, n_v_heads=4,
    // head hv=0 and hv=2 must match (both map to hk=0), while hv=1 maps to hk=1.
    {
        DeltaNetLayerState st2;
        WININFER_CHECK(st2.init(2, 4, 4, 4, 2).is_ok());
        DeltaNetParams p2;
        p2.num_key_heads = 2;
        p2.num_value_heads = 4;
        p2.key_head_dim = 4;
        p2.value_head_dim = 4;
        p2.conv_kernel_dim = 2;
        std::vector<f32> cw(p2.conv_dim() * 2, 1.0f);
        std::vector<f32> al(4, -1.0f);
        std::vector<f32> dt(4, 0.0f);
        std::vector<f32> nw(4, 1.0f);
        p2.conv1d_weight = cw.data();
        p2.a_log = al.data();
        p2.dt_bias = dt.data();
        p2.norm_weight = nw.data();
        p2.a_is_precomputed_neg_exp = true;

        std::vector<f32> qkv2(p2.conv_dim(), 0.0f);
        // hk=0: Q=+1, K=+1 (q.k > 0); hk=1: Q=-1, K=+1 (q.k < 0); V=[1,2,3,4]
        for (u32 i = 0; i < 4; ++i) { qkv2[i] = 1.0f; qkv2[8 + i] = 1.0f; }
        for (u32 i = 0; i < 4; ++i) { qkv2[4 + i] = -1.0f; qkv2[12 + i] = 1.0f; }
        for (u32 h = 0; h < 4; ++h) {
            for (u32 i = 0; i < 4; ++i) qkv2[16 + h * 4 + i] = static_cast<f32>(i + 1);
        }
        std::vector<f32> a2(4, 0.0f), b2(4, 0.5f), z2(16, 1.0f), o2(16, 0.0f);
        WININFER_CHECK(deltanet_step(st2, p2, qkv2.data(), a2.data(), b2.data(), z2.data(), o2.data()).is_ok());
        // hv=0 and hv=2 both use hk=0 => identical output; hv=0 and hv=1 differ
        WININFER_CHECK(std::fabs(o2[0] - o2[8]) < 1e-5f);
        WININFER_CHECK(std::fabs(o2[0] - o2[4]) > 1e-3f);
    }
}

void test_qwen_sparse_attention() {
    using namespace wininfer;
    using namespace wininfer::attention;

    // Small synthetic GQA: 4 Q heads, 2 KV heads, head_dim=8, rot_dim=4, indexer_budget=2
    QwenSparseAttnParams params;
    params.num_heads = 4;
    params.num_kv_heads = 2;
    params.head_dim = 8;
    params.rot_dim = 4;
    params.rope_theta = 10000.0f;
    params.rope_interleaved = false;
    params.apply_qk_norm = false;
    params.indexer_n_heads = 2;
    params.indexer_kv_heads = 1;
    params.indexer_head_dim = 4;
    params.indexer_budget = 2;

    KvCacheLayer cache;
    WININFER_CHECK(cache.init(8, params.num_kv_heads, params.head_dim, params.indexer_kv_heads, params.indexer_head_dim).is_ok());

    const u32 q_dim = params.num_heads * params.head_dim;
    const u32 kv_dim = params.num_kv_heads * params.head_dim;
    const u32 iq_dim = params.indexer_n_heads * params.indexer_head_dim;
    const u32 ik_dim = params.indexer_kv_heads * params.indexer_head_dim;

    // Step 0: single token -> output must equal V[0] exactly (softmax over 1 token is 1.0)
    std::vector<f32> q(q_dim, 0.25f);
    std::vector<f32> k(kv_dim, 0.5f);
    std::vector<f32> v0(kv_dim);
    for (u32 i = 0; i < kv_dim; ++i) {
        v0[i] = static_cast<f32>(i + 1);
    }
    std::vector<f32> idx_q(iq_dim, 1.0f);
    std::vector<f32> idx_k(ik_dim, 1.0f);
    std::vector<f32> out(q_dim, 0.0f);

    WININFER_CHECK(qwen_sparse_attention_step(
        cache, params, 0, q.data(), k.data(), v0.data(), nullptr, idx_q.data(), idx_k.data(), out.data()).is_ok());
    WININFER_CHECK(cache.seq_len == 1);

    // GQA group_size = 2: heads 0,1 attend to kv_head 0; heads 2,3 attend to kv_head 1
    for (u32 h = 0; h < params.num_heads; ++h) {
        const u32 kv_h = h / 2;
        for (u32 d = 0; d < params.head_dim; ++d) {
            const f32 expected = v0[kv_h * params.head_dim + d];
            WININFER_CHECK(std::fabs(out[h * params.head_dim + d] - expected) < 1e-5f);
        }
    }

    // Steps 1 and 2: exercises seq_len > indexer_budget (sparse selection)
    for (u32 pos = 1; pos <= 2; ++pos) {
        std::fill(q.begin(), q.end(), 0.1f * static_cast<f32>(pos + 1));
        std::fill(k.begin(), k.end(), 0.2f * static_cast<f32>(pos + 1));
        std::vector<f32> v(kv_dim, static_cast<f32>(pos + 1));
        std::fill(idx_k.begin(), idx_k.end(), static_cast<f32>(pos));
        WININFER_CHECK(qwen_sparse_attention_step(
            cache, params, pos, q.data(), k.data(), v.data(), nullptr, idx_q.data(), idx_k.data(), out.data()).is_ok());
        for (f32 val : out) {
            WININFER_CHECK(std::isfinite(val));
        }
    }
    WININFER_CHECK(cache.seq_len == 3);
}

void test_sparse_attention_prefill_batch_parity() {
    using namespace wininfer;
    using namespace wininfer::attention;

    constexpr u32 kBatchM = 24;
    QwenSparseAttnParams params;
    params.num_heads = 4;
    params.num_kv_heads = 2;
    params.head_dim = 32;
    params.rot_dim = 0;
    params.apply_qk_norm = false;
    params.indexer_budget = 0;

    const u32 q_dim = params.num_heads * params.head_dim;
    const u32 kv_dim = params.num_kv_heads * params.head_dim;
    std::vector<f32> q_gate_batch(static_cast<size_t>(kBatchM) * q_dim * 2u);
    std::vector<f32> k_batch(static_cast<size_t>(kBatchM) * kv_dim);
    std::vector<f32> v_batch(static_cast<size_t>(kBatchM) * kv_dim);
    for (u32 m = 0; m < kBatchM; ++m) {
        for (u32 i = 0; i < q_dim * 2u; ++i) {
            q_gate_batch[static_cast<size_t>(m) * q_dim * 2u + i] =
                0.2f * std::sin(static_cast<f32>(m * 31u + i * 7u) * 0.013f);
        }
        for (u32 i = 0; i < kv_dim; ++i) {
            k_batch[static_cast<size_t>(m) * kv_dim + i] =
                0.2f * std::cos(static_cast<f32>(m * 17u + i * 5u) * 0.019f);
            v_batch[static_cast<size_t>(m) * kv_dim + i] =
                0.3f * std::sin(static_cast<f32>(m * 13u + i * 11u) * 0.017f);
        }
    }

    KvCacheLayer batch_cache;
    KvCacheLayer step_cache;
    WININFER_CHECK(batch_cache.init(kBatchM, params.num_kv_heads, params.head_dim).is_ok());
    WININFER_CHECK(step_cache.init(kBatchM, params.num_kv_heads, params.head_dim).is_ok());
    cpu::ThreadPool pool(6);
    std::vector<f32> batch_output(static_cast<size_t>(kBatchM) * q_dim, 0.0f);
    WININFER_CHECK(qwen_sparse_attention_batch(
        pool, batch_cache, params, 0, kBatchM,
        q_gate_batch.data(), k_batch.data(), v_batch.data(),
        nullptr, nullptr, batch_output.data()).is_ok());

    std::vector<f32> step_output(q_dim, 0.0f);
    std::vector<f32> q(q_dim);
    std::vector<f32> gate(q_dim);
    std::vector<f32> k(kv_dim);
    f32 max_abs = 0.0f;
    for (u32 m = 0; m < kBatchM; ++m) {
        const f32* qg = q_gate_batch.data() + static_cast<size_t>(m) * q_dim * 2u;
        for (u32 h = 0; h < params.num_heads; ++h) {
            std::copy_n(qg + static_cast<size_t>(h) * 2u * params.head_dim,
                        params.head_dim, q.data() + static_cast<size_t>(h) * params.head_dim);
            std::copy_n(qg + (static_cast<size_t>(h) * 2u + 1u) * params.head_dim,
                        params.head_dim, gate.data() + static_cast<size_t>(h) * params.head_dim);
        }
        std::copy_n(k_batch.data() + static_cast<size_t>(m) * kv_dim, kv_dim, k.data());
        WININFER_CHECK(qwen_sparse_attention_step(
            step_cache, params, m, q.data(), k.data(),
            v_batch.data() + static_cast<size_t>(m) * kv_dim,
            gate.data(), nullptr, nullptr, step_output.data()).is_ok());
        for (u32 i = 0; i < q_dim; ++i) {
            const f32 diff = std::fabs(batch_output[static_cast<size_t>(m) * q_dim + i] - step_output[i]);
            if (diff > max_abs) max_abs = diff;
        }
    }
    WININFER_CHECK(max_abs < 1e-4f);
}

void test_sparse_attention_decode_split_parity() {
    using namespace wininfer;
    using namespace wininfer::attention;

    constexpr u32 kPrefixTokens = 256;
    constexpr u32 kBatchM = 3;
    QwenSparseAttnParams params;
    params.num_heads = 4;
    params.num_kv_heads = 2;
    params.head_dim = 32;
    params.rot_dim = 0;
    params.apply_qk_norm = false;
    params.indexer_budget = 0;

    const u32 q_dim = params.num_heads * params.head_dim;
    const u32 kv_dim = params.num_kv_heads * params.head_dim;
    std::vector<f32> prefix_k(static_cast<size_t>(kPrefixTokens) * kv_dim);
    std::vector<f32> prefix_v(static_cast<size_t>(kPrefixTokens) * kv_dim);
    for (u32 t = 0; t < kPrefixTokens; ++t) {
        for (u32 i = 0; i < kv_dim; ++i) {
            prefix_k[static_cast<size_t>(t) * kv_dim + i] =
                0.2f * std::cos(static_cast<f32>(t * 17u + i * 5u) * 0.019f);
            prefix_v[static_cast<size_t>(t) * kv_dim + i] =
                0.3f * std::sin(static_cast<f32>(t * 13u + i * 11u) * 0.017f);
        }
    }

    std::vector<f32> q_gate_batch(static_cast<size_t>(kBatchM) * q_dim * 2u);
    std::vector<f32> k_batch(static_cast<size_t>(kBatchM) * kv_dim);
    std::vector<f32> v_batch(static_cast<size_t>(kBatchM) * kv_dim);
    for (u32 m = 0; m < kBatchM; ++m) {
        for (u32 i = 0; i < q_dim * 2u; ++i) {
            q_gate_batch[static_cast<size_t>(m) * q_dim * 2u + i] =
                0.2f * std::sin(static_cast<f32>((kPrefixTokens + m) * 31u + i * 7u) * 0.013f);
        }
        for (u32 i = 0; i < kv_dim; ++i) {
            k_batch[static_cast<size_t>(m) * kv_dim + i] =
                0.2f * std::cos(static_cast<f32>((kPrefixTokens + m) * 17u + i * 5u) * 0.019f);
            v_batch[static_cast<size_t>(m) * kv_dim + i] =
                0.3f * std::sin(static_cast<f32>((kPrefixTokens + m) * 13u + i * 11u) * 0.017f);
        }
    }

    KvCacheLayer batch_cache;
    KvCacheLayer step_cache;
    WININFER_CHECK(batch_cache.init(kPrefixTokens + kBatchM, params.num_kv_heads, params.head_dim).is_ok());
    WININFER_CHECK(step_cache.init(kPrefixTokens + kBatchM, params.num_kv_heads, params.head_dim).is_ok());
    WININFER_CHECK(batch_cache.append_batch(prefix_k.data(), prefix_v.data(), nullptr, kPrefixTokens).is_ok());
    WININFER_CHECK(step_cache.append_batch(prefix_k.data(), prefix_v.data(), nullptr, kPrefixTokens).is_ok());

    cpu::ThreadPool pool(6);
    std::vector<f32> batch_output(static_cast<size_t>(kBatchM) * q_dim, 0.0f);
    WININFER_CHECK(qwen_sparse_attention_batch(
        pool, batch_cache, params, kPrefixTokens, kBatchM,
        q_gate_batch.data(), k_batch.data(), v_batch.data(),
        nullptr, nullptr, batch_output.data()).is_ok());

    std::vector<f32> step_output(q_dim, 0.0f);
    std::vector<f32> q(q_dim);
    std::vector<f32> gate(q_dim);
    std::vector<f32> k(kv_dim);
    f32 max_abs = 0.0f;
    for (u32 m = 0; m < kBatchM; ++m) {
        const f32* qg = q_gate_batch.data() + static_cast<size_t>(m) * q_dim * 2u;
        for (u32 h = 0; h < params.num_heads; ++h) {
            std::copy_n(qg + static_cast<size_t>(h) * 2u * params.head_dim,
                        params.head_dim, q.data() + static_cast<size_t>(h) * params.head_dim);
            std::copy_n(qg + (static_cast<size_t>(h) * 2u + 1u) * params.head_dim,
                        params.head_dim, gate.data() + static_cast<size_t>(h) * params.head_dim);
        }
        std::copy_n(k_batch.data() + static_cast<size_t>(m) * kv_dim, kv_dim, k.data());
        WININFER_CHECK(qwen_sparse_attention_step(
            step_cache, params, kPrefixTokens + m, q.data(), k.data(),
            v_batch.data() + static_cast<size_t>(m) * kv_dim,
            gate.data(), nullptr, nullptr, step_output.data()).is_ok());
        for (u32 i = 0; i < q_dim; ++i) {
            const f32 diff = std::fabs(batch_output[static_cast<size_t>(m) * q_dim + i] - step_output[i]);
            if (diff > max_abs) max_abs = diff;
        }
    }
    WININFER_CHECK(max_abs < 1e-4f);
}

void test_bpe_tokenizer() {
    using namespace wininfer;
    using namespace wininfer::tokenizer;

    // Synthetic GPT-2 byte-level vocab
    // Note: space ' ' (0x20) maps to U+0120 ("Ġ" = UTF-8 \xC4\xA0)
    const std::string g_space = "\xC4\xA0";
    std::vector<std::string> tokens = {
        "<unk>",                // 0
        "<|endoftext|>",        // 1
        "<|im_start|>",         // 2
        "<|im_end|>",           // 3
        "h",                    // 4
        "e",                    // 5
        "l",                    // 6
        "o",                    // 7
        "w",                    // 8
        "r",                    // 9
        "d",                    // 10
        g_space,                // 11
        "he",                   // 12
        "ll",                   // 13
        "hello",                // 14
        g_space + "w",          // 15
        g_space + "world",      // 16
        g_space + "wo",         // 17
        g_space + "wor",        // 18
        g_space + "worl",       // 19
        "hel",                  // 20
        "hell",                 // 21
        "\xC4\x8A"              // 22: '\n' (0x0A -> U+010A)
    };
    std::vector<i32> token_types(tokens.size(), 1);
    token_types[0] = 2;
    token_types[1] = 3;
    token_types[2] = 3;
    token_types[3] = 3;

    std::vector<std::string> merges = {
        "h e",
        "he l",
        "hel l",
        "hell o",
        g_space + " w",
        g_space + "w o",
        g_space + "wo r",
        g_space + "wor l",
        g_space + "worl d"
    };

    auto res = BpeTokenizer::from_vocab(tokens, merges, token_types, 1, 1, 1, 0, false);
    WININFER_CHECK(res.is_ok());
    const BpeTokenizer& tok = res.value();

    const std::string input = "<|im_start|>hello world<|im_end|>";
    const std::vector<u32> ids = tok.encode(input);
    WININFER_CHECK(ids.size() == 4);
    WININFER_CHECK(ids[0] == 2);   // <|im_start|>
    WININFER_CHECK(ids[1] == 14);  // hello
    WININFER_CHECK(ids[2] == 16);  // " world"
    WININFER_CHECK(ids[3] == 3);   // <|im_end|>

    WININFER_CHECK(tok.decode(ids, false) == input);
    WININFER_CHECK(tok.decode(ids, true) == "hello world");

    const std::string chat = tok.format_chatml({{"user", "hello"}}, true);
    WININFER_CHECK(chat == "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n");
}

// Text must be split like the model's pretokenize_regex before BPE: "_T" stays together, a run of
// spaces gives its last space to what follows, and digits are never merged.
void test_bpe_pretokenizer_split() {
    using namespace wininfer;
    using namespace wininfer::tokenizer;

    const std::string sp = "\xC4\xA0";  // byte-level symbol for ' ' (U+0120)
    const std::vector<std::string> tokens = {
        "A", "_", "T", "1", "2", "=", sp, "'", "s",  // 0..8
        "_T", sp + "=", "12", "'s"                   // 9..12
    };
    const std::vector<std::string> merges = {"_ T", sp + " =", "1 2", "' s"};
    auto res = BpeTokenizer::from_vocab(tokens, merges, std::vector<i32>(tokens.size(), 1));
    WININFER_CHECK(res.is_ok());
    const BpeTokenizer& tok = res.value();

    WININFER_CHECK((tok.encode("A_T  =12") == std::vector<u32>{0, 9, 6, 10, 3, 4}));
    WININFER_CHECK((tok.encode("A's") == std::vector<u32>{0, 12}));
}

void test_sampler() {
    using namespace wininfer;
    using namespace wininfer::sampler;

    const f32 logits[5] = {1.0f, 5.0f, 2.0f, 4.5f, -1.0f};

    // 1. Greedy argmax
    SamplerConfig greedy_cfg;
    greedy_cfg.temperature = 0.0f;
    Sampler greedy(greedy_cfg);
    WININFER_CHECK(greedy.sample(logits, 5) == 1);

    // Repetition penalty pushes token 1 below token 3
    greedy_cfg.repeat_penalty = 2.0f;
    greedy.set_config(greedy_cfg);
    WININFER_CHECK(greedy.sample(logits, 5, {1}) == 3);

    // 2. Deterministic seeded top-k / top-p
    SamplerConfig stoch_cfg;
    stoch_cfg.temperature = 0.8f;
    stoch_cfg.top_k = 3;
    stoch_cfg.top_p = 0.9f;
    stoch_cfg.seed = 12345;

    Sampler s1(stoch_cfg);
    Sampler s2(stoch_cfg);
    for (int i = 0; i < 10; ++i) {
        const u32 t1 = s1.sample(logits, 5);
        const u32 t2 = s2.sample(logits, 5);
        WININFER_CHECK(t1 == t2);
        WININFER_CHECK(t1 < 5);
    }
}

void test_real_gguf_shard() {
    using namespace wininfer;
    const std::filesystem::path shard_path =
        R"(D:\WinInfer\models\qwen4-35b-a3b\verified\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf)";
    if (!std::filesystem::exists(shard_path)) {
        std::cout << "[SKIP] real GGUF shard not found at " << shard_path.string() << "\n";
        return;
    }

    auto gguf_res = GgufFile::parse_file(shard_path);
    WININFER_CHECK(gguf_res.is_ok());
    const GgufFile& gguf = gguf_res.value();

    auto cfg_res = qwen4::Qwen4Config::from_gguf(gguf);
    WININFER_CHECK(cfg_res.is_ok());
    const qwen4::Qwen4Config& cfg = cfg_res.value();

    WININFER_CHECK(cfg.num_hidden_layers == 40);
    WININFER_CHECK(cfg.hidden_size == 2048);
    WININFER_CHECK(cfg.ple_embed_dim == 128);
    WININFER_CHECK(cfg.num_experts == 256);
    WININFER_CHECK(cfg.num_experts_per_tok == 8);
    WININFER_CHECK(cfg.moe_intermediate_size == 512);
    WININFER_CHECK(cfg.shared_expert_intermediate_size == 512);
    WININFER_CHECK(cfg.full_attention_interval == 4);
    WININFER_CHECK(cfg.hc_count == 4);
    WININFER_CHECK(cfg.hc_lowrank == 256);
    WININFER_CHECK(cfg.num_attention_heads == 16);
    WININFER_CHECK(cfg.num_key_value_heads == 2);
    WININFER_CHECK(cfg.head_dim == 256);
    WININFER_CHECK(cfg.rot_dim() == 64);
    WININFER_CHECK(cfg.indexer_n_heads == 4);
    WININFER_CHECK(cfg.indexer_head_dim == 128);
    WININFER_CHECK(cfg.indexer_budget == 2048);
    WININFER_CHECK(cfg.linear_conv_kernel_dim == 4);
    WININFER_CHECK(cfg.linear_num_key_heads == 16);
    WININFER_CHECK(cfg.linear_num_value_heads == 32);
    WININFER_CHECK(cfg.linear_key_head_dim == 128);
    WININFER_CHECK(cfg.heads_per_ngram == 8);
    WININFER_CHECK(cfg.ngram_size == 3);
    std::cout << "[INFO] ple_layer_ids.size=" << cfg.ple_layer_ids.size() << ":";
    for (u32 id : cfg.ple_layer_ids) {
        std::cout << " " << id;
    }
    std::cout << "\n";
    WININFER_CHECK(!cfg.ple_layer_ids.empty());

    auto tok_res = tokenizer::BpeTokenizer::from_gguf(gguf);
    WININFER_CHECK(tok_res.is_ok());
    const tokenizer::BpeTokenizer& tok = tok_res.value();
    WININFER_CHECK(tok.vocab_size() == cfg.vocab_size);

    const std::string prompt = tok.format_chatml({{"user", "Hello Qwen4!"}}, true);
    const std::vector<u32> ids = tok.encode(prompt);
    WININFER_CHECK(!ids.empty());
    WININFER_CHECK(tok.decode(ids, false) == prompt);
    std::cout << "[PASS] real GGUF shard 00001 verified (vocab=" << tok.vocab_size()
              << ", encoded_tokens=" << ids.size() << ")\n";
}

void test_deltanet_mt_parity() {
    using namespace wininfer;
    using namespace wininfer::recurrent;

    const u32 n_k_heads = 4;
    const u32 n_v_heads = 16;  // tests cyclic hk = hv % n_k_heads
    const u32 k_dim = 16;
    const u32 v_dim = 16;
    const u32 conv_k = 4;
    const u32 conv_dim = 2u * n_k_heads * k_dim + n_v_heads * v_dim;
    const u32 val_dim = n_v_heads * v_dim;

    std::vector<f32> conv_w(conv_dim * conv_k);
    for (u32 i = 0; i < conv_dim * conv_k; ++i) {
        conv_w[i] = 0.1f * static_cast<f32>((i % 7) - 3);
    }
    std::vector<f32> a_log(n_v_heads);
    std::vector<f32> dt_bias(n_v_heads);
    for (u32 hv = 0; hv < n_v_heads; ++hv) {
        a_log[hv] = -0.5f - 0.05f * static_cast<f32>(hv);
        dt_bias[hv] = 0.05f * static_cast<f32>(hv % 5);
    }
    std::vector<f32> norm_w(v_dim, 1.1f);

    DeltaNetParams params;
    params.num_key_heads = n_k_heads;
    params.num_value_heads = n_v_heads;
    params.key_head_dim = k_dim;
    params.value_head_dim = v_dim;
    params.conv_kernel_dim = conv_k;
    params.rms_norm_eps = 1e-6f;
    params.conv1d_weight = conv_w.data();
    params.a_log = a_log.data();
    params.dt_bias = dt_bias.data();
    params.a_is_precomputed_neg_exp = true;
    params.gate_is_sigmoid = true;
    params.norm_weight = norm_w.data();

    DeltaNetLayerState state_st;
    DeltaNetLayerState state_mt;
    WININFER_CHECK(state_st.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());
    WININFER_CHECK(state_mt.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());

    cpu::ThreadPool pool(4);
    std::vector<f32> qkv(conv_dim);
    std::vector<f32> alpha(n_v_heads);
    std::vector<f32> beta(n_v_heads);
    std::vector<f32> z_gate(val_dim);
    std::vector<f32> out_st(val_dim);
    std::vector<f32> out_mt(val_dim);

    for (u32 step = 0; step < 3; ++step) {
        for (u32 i = 0; i < conv_dim; ++i) {
            qkv[i] = 0.05f * static_cast<f32>(((i + step * 3u) % 11u) - 5);
        }
        for (u32 hv = 0; hv < n_v_heads; ++hv) {
            alpha[hv] = 0.1f * static_cast<f32>(hv % 4);
            beta[hv] = 0.2f * static_cast<f32>((hv + step) % 5);
        }
        for (u32 i = 0; i < val_dim; ++i) {
            z_gate[i] = 0.15f * static_cast<f32>((i % 9) - 4);
        }

        WININFER_CHECK(deltanet_step(state_st, params, qkv.data(), alpha.data(), beta.data(), z_gate.data(), out_st.data()).is_ok());
        WININFER_CHECK(deltanet_step_mt(pool, state_mt, params, qkv.data(), alpha.data(), beta.data(), z_gate.data(), out_mt.data()).is_ok());

        for (u32 i = 0; i < val_dim; ++i) {
            WININFER_CHECK(std::fabs(out_st[i] - out_mt[i]) < 1e-5f);
        }
        for (std::size_t i = 0; i < state_st.recurrent_state.size(); ++i) {
            WININFER_CHECK(std::fabs(state_st.recurrent_state[i] - state_mt.recurrent_state[i]) < 1e-5f);
        }
    }
}

void test_deltanet_batch_parity() {
    using namespace wininfer;
    using namespace wininfer::recurrent;

    const u32 n_k_heads = 4;
    const u32 n_v_heads = 16;  // tests cyclic hk = hv % n_k_heads
    const u32 k_dim = 16;
    const u32 v_dim = 16;
    const u32 conv_k = 4;
    const u32 key_dim = n_k_heads * k_dim;
    const u32 val_dim = n_v_heads * v_dim;
    const u32 conv_dim = 2u * key_dim + val_dim;
    const u32 qkvz_stride = conv_dim + val_dim;
    const u32 ba_stride = 2u * n_v_heads;

    std::vector<f32> conv_w(conv_dim * conv_k);
    for (u32 i = 0; i < conv_dim * conv_k; ++i) {
        conv_w[i] = 0.08f * static_cast<f32>(static_cast<i32>(i % 7u) - 3);
    }
    std::vector<f32> conv_b(conv_dim);
    for (u32 i = 0; i < conv_dim; ++i) {
        conv_b[i] = 0.02f * static_cast<f32>(static_cast<i32>(i % 5u) - 2);
    }
    std::vector<f32> a_log(n_v_heads);
    std::vector<f32> dt_bias(n_v_heads);
    for (u32 hv = 0; hv < n_v_heads; ++hv) {
        a_log[hv] = -0.5f - 0.05f * static_cast<f32>(hv);
        dt_bias[hv] = 0.05f * static_cast<f32>(hv % 5u);
    }
    std::vector<f32> norm_w(v_dim, 1.1f);

    DeltaNetParams params;
    params.num_key_heads = n_k_heads;
    params.num_value_heads = n_v_heads;
    params.key_head_dim = k_dim;
    params.value_head_dim = v_dim;
    params.conv_kernel_dim = conv_k;
    params.rms_norm_eps = 1e-6f;
    params.conv1d_weight = conv_w.data();
    params.conv1d_bias = conv_b.data();
    params.a_log = a_log.data();
    params.dt_bias = dt_bias.data();
    params.a_is_precomputed_neg_exp = true;
    params.gate_is_sigmoid = true;
    params.norm_weight = norm_w.data();

    cpu::ThreadPool pool(4);
    const u32 batch_sizes[] = {1u, 8u, 16u, 32u};

    for (u32 batch_m : batch_sizes) {
        DeltaNetLayerState state_seq;
        DeltaNetLayerState state_batch;
        WININFER_CHECK(state_seq.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());
        WININFER_CHECK(state_batch.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());

        std::vector<f32> qkv_gate_batch(static_cast<std::size_t>(batch_m) * qkvz_stride);
        std::vector<f32> beta_alpha_batch(static_cast<std::size_t>(batch_m) * ba_stride);
        std::vector<f32> out_seq(static_cast<std::size_t>(batch_m) * val_dim);
        std::vector<f32> out_batch(static_cast<std::size_t>(batch_m) * val_dim);

        for (u32 m = 0; m < batch_m; ++m) {
            f32* qkvm = qkv_gate_batch.data() + static_cast<std::size_t>(m) * qkvz_stride;
            for (u32 i = 0; i < qkvz_stride; ++i) {
                qkvm[i] = 0.04f * static_cast<f32>(static_cast<i32>((i + m * 5u) % 13u) - 6);
            }
            f32* bam = beta_alpha_batch.data() + static_cast<std::size_t>(m) * ba_stride;
            for (u32 hv = 0; hv < n_v_heads; ++hv) {
                bam[hv] = 0.18f * static_cast<f32>(static_cast<i32>((hv + m * 2u) % 7u) - 3);
                bam[n_v_heads + hv] = 0.12f * static_cast<f32>(static_cast<i32>((hv * 3u + m) % 5u) - 2);
            }

            WININFER_CHECK(deltanet_step_mt(
                pool,
                state_seq,
                params,
                qkvm,
                bam + n_v_heads,
                bam,
                qkvm + conv_dim,
                out_seq.data() + static_cast<std::size_t>(m) * val_dim).is_ok());
        }

        WININFER_CHECK(deltanet_batch_mt(
            pool,
            params,
            state_batch,
            qkv_gate_batch.data(),
            beta_alpha_batch.data(),
            batch_m,
            out_batch.data()).is_ok());

        f32 max_abs_out = 0.0f;
        for (std::size_t i = 0; i < out_seq.size(); ++i) {
            const f32 diff = std::fabs(out_seq[i] - out_batch[i]);
            if (diff > max_abs_out) {
                max_abs_out = diff;
            }
        }
        WININFER_CHECK(max_abs_out < 1e-5f);

        f32 max_abs_state = 0.0f;
        for (std::size_t i = 0; i < state_seq.recurrent_state.size(); ++i) {
            const f32 diff = std::fabs(state_seq.recurrent_state[i] - state_batch.recurrent_state[i]);
            if (diff > max_abs_state) {
                max_abs_state = diff;
            }
        }
        WININFER_CHECK(max_abs_state < 1e-5f);

        f32 max_abs_conv = 0.0f;
        for (std::size_t i = 0; i < state_seq.conv_buffer.size(); ++i) {
            const f32 diff = std::fabs(state_seq.conv_buffer[i] - state_batch.conv_buffer[i]);
            if (diff > max_abs_conv) {
                max_abs_conv = diff;
            }
        }
        WININFER_CHECK(max_abs_conv < 1e-5f);

        WININFER_CHECK(state_seq.conv_pos == state_batch.conv_pos);
        WININFER_CHECK(state_seq.step_count == state_batch.step_count);
    }

    std::cout << "[PASS] deltanet_batch_mt parity (batch_m=1,8,16,32)\n";
}

void test_deltanet_chunked_parity() {
    using namespace wininfer;
    using namespace wininfer::recurrent;

    const u32 n_k_heads = 2;
    const u32 n_v_heads = 4;  // tests cyclic hk = hv % n_k_heads
    const u32 k_dim = 128;
    const u32 v_dim = 128;
    const u32 conv_k = 4;
    const u32 key_dim = n_k_heads * k_dim;
    const u32 val_dim = n_v_heads * v_dim;
    const u32 conv_dim = 2u * key_dim + val_dim;
    const u32 qkvz_stride = conv_dim + val_dim;
    const u32 ba_stride = 2u * n_v_heads;

    std::vector<f32> conv_w(static_cast<std::size_t>(conv_dim) * conv_k);
    for (u32 i = 0; i < conv_dim * conv_k; ++i) {
        conv_w[i] = 0.07f * static_cast<f32>(static_cast<i32>(i % 9u) - 4);
    }
    std::vector<f32> conv_b(conv_dim);
    for (u32 i = 0; i < conv_dim; ++i) {
        conv_b[i] = 0.015f * static_cast<f32>(static_cast<i32>(i % 7u) - 3);
    }
    std::vector<f32> a_log(n_v_heads);
    std::vector<f32> dt_bias(n_v_heads);
    for (u32 hv = 0; hv < n_v_heads; ++hv) {
        a_log[hv] = -0.4f - 0.1f * static_cast<f32>(hv);
        dt_bias[hv] = 0.08f * static_cast<f32>(hv % 3u);
    }
    std::vector<f32> norm_w(v_dim);
    for (u32 j = 0; j < v_dim; ++j) {
        norm_w[j] = 0.9f + 0.02f * static_cast<f32>(j % 11u);
    }

    DeltaNetParams params;
    params.num_key_heads = n_k_heads;
    params.num_value_heads = n_v_heads;
    params.key_head_dim = k_dim;
    params.value_head_dim = v_dim;
    params.conv_kernel_dim = conv_k;
    params.rms_norm_eps = 1e-6f;
    params.conv1d_weight = conv_w.data();
    params.conv1d_bias = conv_b.data();
    params.a_log = a_log.data();
    params.dt_bias = dt_bias.data();
    params.a_is_precomputed_neg_exp = true;
    params.gate_is_sigmoid = true;
    params.norm_weight = norm_w.data();

    cpu::ThreadPool pool(4);

    auto compare_vecs = [](const std::vector<f32>& ref,
                           const std::vector<f32>& test) -> std::pair<f32, f64> {
        WININFER_CHECK(ref.size() == test.size());
        f32 max_abs = 0.0f;
        f64 dot = 0.0;
        f64 norm_ref = 0.0;
        f64 norm_test = 0.0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            WININFER_CHECK(std::isfinite(ref[i]));
            WININFER_CHECK(std::isfinite(test[i]));
            const f32 d = std::fabs(ref[i] - test[i]);
            if (d > max_abs) {
                max_abs = d;
            }
            const f64 rv = static_cast<f64>(ref[i]);
            const f64 tv = static_cast<f64>(test[i]);
            dot += rv * tv;
            norm_ref += rv * rv;
            norm_test += tv * tv;
        }
        const f64 denom = std::sqrt(norm_ref) * std::sqrt(norm_test);
        const f64 cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
        return {max_abs, cos_sim};
    };

    const u32 chunk_sizes[] = {4u, 8u, 16u, 32u};
    const u32 batch_sizes[] = {1u, 7u, 16u, 25u, 32u, 45u};

    for (u32 chunk_sz : chunk_sizes) {
        for (u32 batch_m : batch_sizes) {
            DeltaNetLayerState state_seq;
            DeltaNetLayerState state_chunked;
            WININFER_CHECK(state_seq.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());
            WININFER_CHECK(state_chunked.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());

            std::vector<f32> qkv_gate_batch(static_cast<std::size_t>(batch_m) * qkvz_stride);
            std::vector<f32> beta_alpha_batch(static_cast<std::size_t>(batch_m) * ba_stride);
            std::vector<f32> out_seq(static_cast<std::size_t>(batch_m) * val_dim);
            std::vector<f32> out_chunked(static_cast<std::size_t>(batch_m) * val_dim);

            for (u32 m = 0; m < batch_m; ++m) {
                f32* qkvm = qkv_gate_batch.data() + static_cast<std::size_t>(m) * qkvz_stride;
                for (u32 i = 0; i < qkvz_stride; ++i) {
                    qkvm[i] = 0.05f * std::sin(static_cast<f32>(m * 17u + i * 3u) * 0.07f);
                }
                f32* bam = beta_alpha_batch.data() + static_cast<std::size_t>(m) * ba_stride;
                for (u32 hv = 0; hv < n_v_heads; ++hv) {
                    bam[hv] = 0.25f * std::cos(static_cast<f32>(m * 5u + hv * 3u) * 0.19f);
                    bam[n_v_heads + hv] = 0.15f * std::sin(static_cast<f32>(m * 7u + hv * 5u) * 0.13f);
                }

                WININFER_CHECK(deltanet_step_mt(
                    pool,
                    state_seq,
                    params,
                    qkvm,
                    bam + n_v_heads,
                    bam,
                    qkvm + conv_dim,
                    out_seq.data() + static_cast<std::size_t>(m) * val_dim).is_ok());
            }

            DeltaNetBatchStats stats{};
            WININFER_CHECK(deltanet_batch_mt(
                pool,
                params,
                state_chunked,
                qkv_gate_batch.data(),
                beta_alpha_batch.data(),
                batch_m,
                out_chunked.data(),
                DeltaNetBackend::Chunked,
                chunk_sz,
                &stats).is_ok());

            WININFER_CHECK(stats.effective_chunk_size == chunk_sz);
            WININFER_CHECK(stats.conv_norm_ms >= 0.0);
            WININFER_CHECK(stats.recurrence_ms >= 0.0);

            const auto [out_max_abs, out_cos] = compare_vecs(out_seq, out_chunked);
            const auto [st_max_abs, st_cos] = compare_vecs(state_seq.recurrent_state, state_chunked.recurrent_state);
            const auto [cv_max_abs, cv_cos] = compare_vecs(state_seq.conv_buffer, state_chunked.conv_buffer);

            WININFER_CHECK(out_max_abs < 1e-4f);
            WININFER_CHECK(out_cos > 0.999999);
            WININFER_CHECK(st_max_abs < 1e-4f);
            WININFER_CHECK(st_cos > 0.999999);
            WININFER_CHECK(cv_max_abs < 1e-4f);
            WININFER_CHECK(cv_cos > 0.999999);
            WININFER_CHECK(state_seq.conv_pos == state_chunked.conv_pos);
            WININFER_CHECK(state_seq.step_count == state_chunked.step_count);
        }
    }

    // Multi-chunk continuity across two back-to-back deltanet_batch_mt calls (25 + 17 = 42 steps)
    {
        constexpr u32 kBatch1 = 25u;
        constexpr u32 kBatch2 = 17u;
        constexpr u32 kTotal = kBatch1 + kBatch2;

        DeltaNetLayerState state_seq;
        DeltaNetLayerState state_chunked;
        WININFER_CHECK(state_seq.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());
        WININFER_CHECK(state_chunked.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k).is_ok());

        std::vector<f32> qkv_gate_all(static_cast<std::size_t>(kTotal) * qkvz_stride);
        std::vector<f32> beta_alpha_all(static_cast<std::size_t>(kTotal) * ba_stride);
        std::vector<f32> out_seq(static_cast<std::size_t>(kTotal) * val_dim);
        std::vector<f32> out_chunked(static_cast<std::size_t>(kTotal) * val_dim);

        for (u32 m = 0; m < kTotal; ++m) {
            f32* qkvm = qkv_gate_all.data() + static_cast<std::size_t>(m) * qkvz_stride;
            for (u32 i = 0; i < qkvz_stride; ++i) {
                qkvm[i] = 0.06f * std::cos(static_cast<f32>(m * 13u + i * 7u) * 0.05f);
            }
            f32* bam = beta_alpha_all.data() + static_cast<std::size_t>(m) * ba_stride;
            for (u32 hv = 0; hv < n_v_heads; ++hv) {
                bam[hv] = 0.30f * std::sin(static_cast<f32>(m * 11u + hv * 2u) * 0.17f);
                bam[n_v_heads + hv] = 0.20f * std::cos(static_cast<f32>(m * 3u + hv * 9u) * 0.11f);
            }
            WININFER_CHECK(deltanet_step_mt(
                pool,
                state_seq,
                params,
                qkvm,
                bam + n_v_heads,
                bam,
                qkvm + conv_dim,
                out_seq.data() + static_cast<std::size_t>(m) * val_dim).is_ok());
        }

        WININFER_CHECK(deltanet_batch_mt(
            pool,
            params,
            state_chunked,
            qkv_gate_all.data(),
            beta_alpha_all.data(),
            kBatch1,
            out_chunked.data(),
            DeltaNetBackend::Chunked,
            16u).is_ok());

        WININFER_CHECK(deltanet_batch_mt(
            pool,
            params,
            state_chunked,
            qkv_gate_all.data() + static_cast<std::size_t>(kBatch1) * qkvz_stride,
            beta_alpha_all.data() + static_cast<std::size_t>(kBatch1) * ba_stride,
            kBatch2,
            out_chunked.data() + static_cast<std::size_t>(kBatch1) * val_dim,
            DeltaNetBackend::Chunked,
            8u).is_ok());

        const auto [out_max_abs, out_cos] = compare_vecs(out_seq, out_chunked);
        const auto [st_max_abs, st_cos] = compare_vecs(state_seq.recurrent_state, state_chunked.recurrent_state);
        const auto [cv_max_abs, cv_cos] = compare_vecs(state_seq.conv_buffer, state_chunked.conv_buffer);

        WININFER_CHECK(out_max_abs < 1e-4f);
        WININFER_CHECK(out_cos > 0.999999);
        WININFER_CHECK(st_max_abs < 1e-4f);
        WININFER_CHECK(st_cos > 0.999999);
        WININFER_CHECK(cv_max_abs < 1e-4f);
        WININFER_CHECK(cv_cos > 0.999999);
        WININFER_CHECK(state_seq.conv_pos == state_chunked.conv_pos);
        WININFER_CHECK(state_seq.step_count == state_chunked.step_count);
    }

    std::cout << "[PASS] deltanet_chunked_parity (chunk_size=4,8,16,32; batch_m=1,7,16,25,32,45; continuity)\n";
}

void test_moe_q4k_fused_parity() {
    using namespace wininfer;
    using namespace wininfer::moe;

    const u32 num_experts = 4;
    const u32 top_k = 2;
    const u32 hidden = 256;
    const u32 inter = 256;

    std::vector<f32> router_w(num_experts * hidden, 0.0f);
    router_w[1 * hidden + 0] = 3.0f;
    router_w[3 * hidden + 0] = 1.5f;

    auto make_q4k_matrix = [](u32 count, u32 rows, u32 cols, u8 seed) {
        std::vector<cpu::BlockQ4_K> blocks(static_cast<u64>(count) * rows * (cols / cpu::kQK_K));
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            blocks[b].d = cpu::fp32_to_fp16(0.0005f);
            blocks[b].dmin = cpu::fp32_to_fp16(0.0001f);
            for (u32 s = 0; s < 12; ++s) {
                blocks[b].scales[s] = static_cast<u8>((s + seed + b) & 0x3Fu);
            }
            for (u32 q = 0; q < cpu::kQK_K / 2; ++q) {
                const u8 lo = static_cast<u8>((q + b + seed) & 0x0Fu);
                const u8 hi = static_cast<u8>((q * 3u + b + seed) & 0x0Fu);
                blocks[b].qs[q] = static_cast<u8>(lo | (hi << 4));
            }
        }
        return blocks;
    };

    auto gate_exps = make_q4k_matrix(num_experts, inter, hidden, 1);
    auto up_exps = make_q4k_matrix(num_experts, inter, hidden, 5);
    auto down_exps = make_q4k_matrix(num_experts, hidden, inter, 9);

    std::vector<f32> input(hidden);
    for (u32 i = 0; i < hidden; ++i) {
        input[i] = 0.02f * static_cast<f32>((static_cast<int>(i) % 13) - 6);
    }
    input[0] = 1.0f;

    MoeLayerWeights mw;
    mw.num_experts = num_experts;
    mw.top_k = top_k;
    mw.hidden_size = hidden;
    mw.moe_intermediate_size = inter;
    mw.shared_intermediate_size = 0;
    mw.norm_topk_prob = true;
    mw.router_weight = reinterpret_cast<const u8*>(router_w.data());
    mw.router_ggml_type = cpu::kGGMLTypeF32;
    mw.gate_exps_data = reinterpret_cast<const u8*>(gate_exps.data());
    mw.gate_exps_type = cpu::kGGMLTypeQ4_K;
    mw.up_exps_data = reinterpret_cast<const u8*>(up_exps.data());
    mw.up_exps_type = cpu::kGGMLTypeQ4_K;
    mw.down_exps_data = reinterpret_cast<const u8*>(down_exps.data());
    mw.down_exps_type = cpu::kGGMLTypeQ4_K;

    cpu::ThreadPool pool(4);
    MoeWorkspace ws;
    std::vector<f32> out_fast(hidden, 0.0f);
    WININFER_CHECK(run_moe_layer(pool, mw, input.data(), out_fast.data(), ws).is_ok());
    WININFER_CHECK(ws.q4k_fast_dispatches == 1);

    // Reference computation using vec_dot_q4_k_f32_ref
    std::vector<f32> r_logits(num_experts, 0.0f);
    for (u32 e = 0; e < num_experts; ++e) {
        for (u32 c = 0; c < hidden; ++c) {
            r_logits[e] += router_w[e * hidden + c] * input[c];
        }
    }
    u32 ref_idx[2]{};
    f32 ref_w[2]{};
    WININFER_CHECK(select_top_k_experts(r_logits.data(), num_experts, top_k, true, ref_idx, ref_w).is_ok());

    std::vector<f32> out_ref(hidden, 0.0f);
    const u64 blocks_per_row = hidden / cpu::kQK_K;
    for (u32 k = 0; k < top_k; ++k) {
        const u32 e = ref_idx[k];
        std::vector<f32> act(inter);
        for (u32 r = 0; r < inter; ++r) {
            const auto* g_row = gate_exps.data() + (static_cast<u64>(e) * inter + r) * blocks_per_row;
            const auto* u_row = up_exps.data() + (static_cast<u64>(e) * inter + r) * blocks_per_row;
            const f32 g = cpu::vec_dot_q4_k_f32_ref(g_row, input.data(), hidden);
            const f32 u = cpu::vec_dot_q4_k_f32_ref(u_row, input.data(), hidden);
            act[r] = (g / (1.0f + std::exp(-g))) * u;
        }
        for (u32 r = 0; r < hidden; ++r) {
            const auto* d_row = down_exps.data() + (static_cast<u64>(e) * hidden + r) * blocks_per_row;
            out_ref[r] += ref_w[k] * cpu::vec_dot_q4_k_f32_ref(d_row, act.data(), inter);
        }
    }

    f32 max_diff = 0.0f;
    for (u32 r = 0; r < hidden; ++r) {
        WININFER_CHECK(std::isfinite(out_fast[r]));
        const f32 diff = std::fabs(out_fast[r] - out_ref[r]);
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    std::cout << "[INFO] moe_q4k_parity out_fast[0]=" << out_fast[0]
              << " out_ref[0]=" << out_ref[0] << " max_diff=" << max_diff << "\n";
    WININFER_CHECK(max_diff < 5e-3f);
}

void test_moe_batch_parity() {
    using namespace wininfer;
    using namespace wininfer::moe;

    const u32 num_experts = 4;
    const u32 top_k = 2;
    const u32 hidden = 256;
    const u32 inter = 256;
    const u32 sh_inter = 64;
    const u32 batch_m = 3;

    std::vector<f32> router_w(num_experts * hidden, 0.0f);
    // Token 0 picks experts 1 & 3, token 1 picks 1 & 2 (overlaps 1!), token 2 picks 3 & 0 (overlaps 3!)
    router_w[0 * hidden + 2] = 4.0f;
    router_w[1 * hidden + 0] = 3.0f;
    router_w[1 * hidden + 1] = 2.0f;
    router_w[2 * hidden + 1] = 3.5f;
    router_w[3 * hidden + 0] = 2.0f;
    router_w[3 * hidden + 2] = 2.5f;

    auto make_q4k_matrix = [](u32 count, u32 rows, u32 cols, u8 seed) {
        std::vector<cpu::BlockQ4_K> blocks(static_cast<u64>(count) * rows * (cols / cpu::kQK_K));
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            blocks[b].d = cpu::fp32_to_fp16(0.0005f);
            blocks[b].dmin = cpu::fp32_to_fp16(0.0001f);
            for (u32 s = 0; s < 12; ++s) {
                blocks[b].scales[s] = static_cast<u8>((s + seed + b) & 0x3Fu);
            }
            for (u32 q = 0; q < cpu::kQK_K / 2; ++q) {
                const u8 lo = static_cast<u8>((q + b + seed) & 0x0Fu);
                const u8 hi = static_cast<u8>((q * 3u + b + seed) & 0x0Fu);
                blocks[b].qs[q] = static_cast<u8>(lo | (hi << 4));
            }
        }
        return blocks;
    };

    auto gate_exps = make_q4k_matrix(num_experts, inter, hidden, 2);
    auto up_exps = make_q4k_matrix(num_experts, inter, hidden, 6);
    auto down_exps = make_q4k_matrix(num_experts, hidden, inter, 10);

    std::vector<f32> sh_gate(sh_inter * hidden);
    std::vector<f32> sh_up(sh_inter * hidden);
    std::vector<f32> sh_down(hidden * sh_inter);
    std::vector<f32> sh_out_gate(hidden);
    for (std::size_t i = 0; i < sh_gate.size(); ++i) sh_gate[i] = 0.01f * static_cast<f32>(static_cast<i32>(i % 7) - 3);
    for (std::size_t i = 0; i < sh_up.size(); ++i) sh_up[i] = 0.01f * static_cast<f32>(static_cast<i32>(i % 5) - 2);
    for (std::size_t i = 0; i < sh_down.size(); ++i) sh_down[i] = 0.01f * static_cast<f32>(static_cast<i32>(i % 9) - 4);
    for (std::size_t i = 0; i < sh_out_gate.size(); ++i) sh_out_gate[i] = 0.02f * static_cast<f32>(static_cast<i32>(i % 3) - 1);

    std::vector<f32> input_batch(static_cast<u64>(batch_m) * hidden);
    for (u32 m = 0; m < batch_m; ++m) {
        f32* row = input_batch.data() + static_cast<u64>(m) * hidden;
        for (u32 i = 0; i < hidden; ++i) {
            row[i] = 0.02f * static_cast<f32>(static_cast<i32>((i + m * 5u) % 13u) - 6);
        }
        row[m] = 1.0f;
    }

    MoeLayerWeights mw;
    mw.num_experts = num_experts;
    mw.top_k = top_k;
    mw.hidden_size = hidden;
    mw.moe_intermediate_size = inter;
    mw.shared_intermediate_size = sh_inter;
    mw.norm_topk_prob = true;
    mw.router_weight = reinterpret_cast<const u8*>(router_w.data());
    mw.router_ggml_type = cpu::kGGMLTypeF32;
    mw.gate_exps_data = reinterpret_cast<const u8*>(gate_exps.data());
    mw.gate_exps_type = cpu::kGGMLTypeQ4_K;
    mw.up_exps_data = reinterpret_cast<const u8*>(up_exps.data());
    mw.up_exps_type = cpu::kGGMLTypeQ4_K;
    mw.down_exps_data = reinterpret_cast<const u8*>(down_exps.data());
    mw.down_exps_type = cpu::kGGMLTypeQ4_K;
    mw.shared_gate_data = reinterpret_cast<const u8*>(sh_gate.data());
    mw.shared_gate_type = cpu::kGGMLTypeF32;
    mw.shared_up_data = reinterpret_cast<const u8*>(sh_up.data());
    mw.shared_up_type = cpu::kGGMLTypeF32;
    mw.shared_down_data = reinterpret_cast<const u8*>(sh_down.data());
    mw.shared_down_type = cpu::kGGMLTypeF32;
    mw.shared_out_gate_data = reinterpret_cast<const u8*>(sh_out_gate.data());
    mw.shared_out_gate_type = cpu::kGGMLTypeF32;

    cpu::ThreadPool pool(4);
    MoeWorkspace ws;
    std::vector<f32> out_single(static_cast<u64>(batch_m) * hidden, 0.0f);
    std::vector<f32> out_batch(static_cast<u64>(batch_m) * hidden, 0.0f);

    for (u32 m = 0; m < batch_m; ++m) {
        WININFER_CHECK(run_moe_layer(
            pool, mw,
            input_batch.data() + static_cast<u64>(m) * hidden,
            out_single.data() + static_cast<u64>(m) * hidden,
            ws).is_ok());
    }

    WININFER_CHECK(run_moe_layer_batch(pool, mw, input_batch.data(), out_batch.data(), batch_m, ws).is_ok());

    f32 max_abs = 0.0f;
    for (std::size_t i = 0; i < out_batch.size(); ++i) {
        WININFER_CHECK(std::isfinite(out_batch[i]));
        const f32 d = std::fabs(out_batch[i] - out_single[i]);
        if (d > max_abs) max_abs = d;
    }
    std::cout << "[INFO] moe_batch_parity batch_m=" << batch_m
              << " unique_experts=" << ws.batch_unique_experts.size()
              << " max_abs=" << max_abs << "\n";
    WININFER_CHECK(max_abs < 1e-4f);
}

void test_sparse_attn_kv_hierarchy_parity() {
    using namespace wininfer;
    using namespace wininfer::attention;
    using namespace wininfer::kv;

    constexpr u32 kNumTokens = 192;  // 3 blocks of 64
    QwenSparseAttnParams params;
    params.num_heads = 4;
    params.num_kv_heads = 2;
    params.head_dim = 128;
    params.rot_dim = 32;
    params.rope_theta = 10000.0f;
    params.rope_interleaved = true;
    params.apply_qk_norm = true;
    params.indexer_n_heads = 2;
    params.indexer_kv_heads = 1;
    params.indexer_head_dim = 32;
    params.indexer_budget = 96;

    const u32 q_dim = params.num_heads * params.head_dim;
    const u32 kv_dim = params.num_kv_heads * params.head_dim;
    const u32 iq_dim = params.indexer_n_heads * params.indexer_head_dim;
    const u32 ik_dim = params.indexer_kv_heads * params.indexer_head_dim;

    // Generate deterministic inputs per token
    std::vector<f32> q_inputs(static_cast<size_t>(kNumTokens) * q_dim);
    std::vector<f32> k_inputs(static_cast<size_t>(kNumTokens) * kv_dim);
    std::vector<f32> v_inputs(static_cast<size_t>(kNumTokens) * kv_dim);
    std::vector<f32> iq_inputs(static_cast<size_t>(kNumTokens) * iq_dim);
    std::vector<f32> ik_inputs(static_cast<size_t>(kNumTokens) * ik_dim);

    for (u32 t = 0; t < kNumTokens; ++t) {
        for (u32 i = 0; i < q_dim; ++i) {
            q_inputs[static_cast<size_t>(t) * q_dim + i] =
                0.25f * std::sin(static_cast<f32>(t * 17u + i * 3u) * 0.13f);
        }
        for (u32 i = 0; i < kv_dim; ++i) {
            k_inputs[static_cast<size_t>(t) * kv_dim + i] =
                0.25f * std::cos(static_cast<f32>(t * 13u + i * 5u) * 0.11f);
            v_inputs[static_cast<size_t>(t) * kv_dim + i] =
                0.30f * std::sin(static_cast<f32>(t * 7u + i * 11u) * 0.09f);
        }
        for (u32 i = 0; i < iq_dim; ++i) {
            iq_inputs[static_cast<size_t>(t) * iq_dim + i] =
                0.20f * std::sin(static_cast<f32>(t * 5u + i * 7u) * 0.17f);
        }
        for (u32 i = 0; i < ik_dim; ++i) {
            ik_inputs[static_cast<size_t>(t) * ik_dim + i] =
                0.20f * std::cos(static_cast<f32>(t * 11u + i * 3u) * 0.19f);
        }
    }

    // 1. Reference run (hierarchy == nullptr)
    KvCacheLayer ref_cache;
    WININFER_CHECK(ref_cache.init(
        kNumTokens, params.num_kv_heads, params.head_dim,
        params.indexer_kv_heads, params.indexer_head_dim).is_ok());

    std::vector<f32> ref_outputs(static_cast<size_t>(kNumTokens) * q_dim, 0.0f);
    std::vector<f32> q_buf(q_dim);
    std::vector<f32> k_buf(kv_dim);
    for (u32 t = 0; t < kNumTokens; ++t) {
        std::copy_n(q_inputs.data() + static_cast<size_t>(t) * q_dim, q_dim, q_buf.data());
        std::copy_n(k_inputs.data() + static_cast<size_t>(t) * kv_dim, kv_dim, k_buf.data());
        WININFER_CHECK(qwen_sparse_attention_step(
            ref_cache,
            params,
            t,
            q_buf.data(),
            k_buf.data(),
            v_inputs.data() + static_cast<size_t>(t) * kv_dim,
            nullptr,
            iq_inputs.data() + static_cast<size_t>(t) * iq_dim,
            ik_inputs.data() + static_cast<size_t>(t) * ik_dim,
            ref_outputs.data() + static_cast<size_t>(t) * q_dim).is_ok());
    }

    std::uint64_t pid = 0;
#ifdef _WIN32
    pid = static_cast<std::uint64_t>(GetCurrentProcessId());
#endif
    const auto stamp = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path base_dir =
        std::filesystem::path("D:\\WinInfer\\temp") /
        ("test_qwen4_attn_kv_" + std::to_string(pid) + "_" + std::to_string(stamp));
    struct TempDirGuard {
        std::filesystem::path dir;
        ~TempDirGuard() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } temp_guard{base_dir};
    std::error_code ec;
    std::filesystem::remove_all(base_dir, ec);

    auto run_and_compare = [&](const char* label, KvCacheMode mode, KvCompression comp, f32 tol, const char* sub) {
        const std::filesystem::path dir = base_dir / sub;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);

        KvMemoryConfig cfg;
        cfg.mode = mode;
        cfg.compression = comp;
        cfg.ram_budget_bytes = 128ULL * 1024ULL;  // 128 KB -> 3 blocks (192 KB) spill to SSD
        cfg.ssd_budget_bytes = 64ULL * 1024ULL * 1024ULL;
        cfg.block_size_tokens = 64;
        cfg.prefetch_enabled = true;
        cfg.prefetch_budget_blocks = 4;
        cfg.stats_enabled = true;
        cfg.cache_dir = dir.string();

        KvHierarchy hier;
        WININFER_CHECK(hier.init(cfg, 1, params.num_kv_heads, params.head_dim, 0x1234ULL, 0x5678ULL, 1).is_ok());

        KvCacheLayer cache;
        WININFER_CHECK(cache.init(
            kNumTokens, params.num_kv_heads, params.head_dim,
            params.indexer_kv_heads, params.indexer_head_dim, &hier, 0).is_ok());
        WININFER_CHECK(cache.k_cache.empty());
        WININFER_CHECK(cache.v_cache.empty());

        std::vector<f32> out_buf(q_dim, 0.0f);
        f32 max_abs = 0.0f;
        for (u32 t = 0; t < kNumTokens; ++t) {
            std::copy_n(q_inputs.data() + static_cast<size_t>(t) * q_dim, q_dim, q_buf.data());
            std::copy_n(k_inputs.data() + static_cast<size_t>(t) * kv_dim, kv_dim, k_buf.data());
            WININFER_CHECK(qwen_sparse_attention_step(
                cache,
                params,
                t,
                q_buf.data(),
                k_buf.data(),
                v_inputs.data() + static_cast<size_t>(t) * kv_dim,
                nullptr,
                iq_inputs.data() + static_cast<size_t>(t) * iq_dim,
                ik_inputs.data() + static_cast<size_t>(t) * ik_dim,
                out_buf.data()).is_ok());

            const f32* ref_t = ref_outputs.data() + static_cast<size_t>(t) * q_dim;
            for (u32 i = 0; i < q_dim; ++i) {
                WININFER_CHECK(std::isfinite(out_buf[i]));
                const f32 d = std::fabs(out_buf[i] - ref_t[i]);
                if (d > max_abs) {
                    max_abs = d;
                }
            }
        }

        const KvCacheTelemetry tel = hier.telemetry();
        std::cout << "[INFO] sparse_attn_kv_hierarchy_parity (" << label << ")"
                  << " max_abs=" << max_abs
                  << " ssd_writes=" << tel.ssd_writes
                  << " ssd_reads=" << tel.ssd_reads << "\n";
        WININFER_CHECK(tel.ssd_writes > 0);
        WININFER_CHECK(tel.ssd_reads > 0);
        WININFER_CHECK(max_abs < tol);

        WININFER_CHECK(hier.shutdown().is_ok());
    };

    run_and_compare("Hybrid+NoneF32", KvCacheMode::Hybrid, KvCompression::NoneF32, 1e-5f, "hybrid_f32");
    run_and_compare("Hybrid+Fp16", KvCacheMode::Hybrid, KvCompression::Fp16, 5e-3f, "hybrid_fp16");
    run_and_compare("SsdBacked+Int8", KvCacheMode::SsdBacked, KvCompression::Int8, 5e-2f, "ssd_int8");
}

void test_sparse_indexer_equivalence() {
    using namespace wininfer;
    using namespace wininfer::attention;

    constexpr u32 kMaxSeq = 4096;
    constexpr u32 kPrefillTokens = 2400;
    constexpr u32 kBatchM = 32;

    QwenSparseAttnParams params;
    params.num_heads = 16;
    params.num_kv_heads = 2;
    params.head_dim = 256;
    params.indexer_n_heads = 4;
    params.indexer_kv_heads = 1;
    params.indexer_head_dim = 128;
    params.indexer_budget = 2048;

    const u32 q_dim = params.num_heads * params.head_dim;
    const u32 kv_dim = params.num_kv_heads * params.head_dim;
    const u32 iq_dim = params.indexer_n_heads * params.indexer_head_dim;
    const u32 ik_dim = params.indexer_kv_heads * params.indexer_head_dim;

    // Deterministic prefill KV + indexer-K history (2400 tokens > 2048 indexer_budget)
    std::vector<f32> prefill_k(static_cast<size_t>(kPrefillTokens) * kv_dim);
    std::vector<f32> prefill_v(static_cast<size_t>(kPrefillTokens) * kv_dim);
    std::vector<f32> prefill_idx_k(static_cast<size_t>(kPrefillTokens) * ik_dim);
    for (u32 t = 0; t < kPrefillTokens; ++t) {
        for (u32 i = 0; i < kv_dim; ++i) {
            prefill_k[static_cast<size_t>(t) * kv_dim + i] =
                0.25f * std::cos(static_cast<f32>(t * 7u + i * 3u) * 0.031f);
            prefill_v[static_cast<size_t>(t) * kv_dim + i] =
                0.35f * std::sin(static_cast<f32>(t * 11u + i * 5u) * 0.023f);
        }
        for (u32 i = 0; i < ik_dim; ++i) {
            prefill_idx_k[static_cast<size_t>(t) * ik_dim + i] =
                0.30f * std::cos(static_cast<f32>(t * 13u + i * 7u) * 0.041f);
        }
    }

    // Deterministic query batch [batch_m = 32] at start_pos = 2400
    const size_t q_gate_elems = static_cast<size_t>(kBatchM) * q_dim * 2ULL;
    const size_t kv_batch_elems = static_cast<size_t>(kBatchM) * kv_dim;
    const size_t iq_batch_elems = static_cast<size_t>(kBatchM) * iq_dim;
    const size_t ik_batch_elems = static_cast<size_t>(kBatchM) * ik_dim;

    std::vector<f32> q_gate_init(q_gate_elems);
    std::vector<f32> k_init(kv_batch_elems);
    std::vector<f32> v_batch(kv_batch_elems);
    std::vector<f32> idx_q_batch(iq_batch_elems);
    std::vector<f32> idx_k_batch(ik_batch_elems);

    for (u32 m = 0; m < kBatchM; ++m) {
        const u32 pos = kPrefillTokens + m;
        for (u32 i = 0; i < q_dim * 2u; ++i) {
            q_gate_init[static_cast<size_t>(m) * q_dim * 2ULL + i] =
                0.22f * std::sin(static_cast<f32>(pos * 5u + i * 3u) * 0.029f);
        }
        for (u32 i = 0; i < kv_dim; ++i) {
            k_init[static_cast<size_t>(m) * kv_dim + i] =
                0.25f * std::cos(static_cast<f32>(pos * 7u + i * 3u) * 0.031f);
            v_batch[static_cast<size_t>(m) * kv_dim + i] =
                0.35f * std::sin(static_cast<f32>(pos * 11u + i * 5u) * 0.023f);
        }
        for (u32 i = 0; i < iq_dim; ++i) {
            idx_q_batch[static_cast<size_t>(m) * iq_dim + i] =
                0.28f * std::sin(static_cast<f32>(pos * 17u + i * 9u) * 0.037f);
        }
        for (u32 i = 0; i < ik_dim; ++i) {
            idx_k_batch[static_cast<size_t>(m) * ik_dim + i] =
                0.30f * std::cos(static_cast<f32>(pos * 13u + i * 7u) * 0.041f);
        }
    }

    cpu::ThreadPool pool(4);

    auto run_backend = [&](const IndexerConfig& cfg,
                           cuda::CudaBackend* cuda_backend,
                           std::vector<f32>& out_batch,
                           u32 batch) {
        KvCacheLayer cache;
        WININFER_CHECK(cache.init(
            kMaxSeq,
            params.num_kv_heads,
            params.head_dim,
            params.indexer_kv_heads,
            params.indexer_head_dim).is_ok());
        WININFER_CHECK(cache.append_batch(
            prefill_k.data(),
            prefill_v.data(),
            prefill_idx_k.data(),
            kPrefillTokens).is_ok());

        std::vector<f32> q_gate_work = q_gate_init;
        std::vector<f32> k_work = k_init;
        out_batch.assign(static_cast<size_t>(batch) * q_dim, 0.0f);

        WININFER_CHECK(qwen_sparse_attention_batch(
            pool,
            cache,
            params,
            kPrefillTokens,
            batch,
            q_gate_work.data(),
            k_work.data(),
            v_batch.data(),
            idx_q_batch.data(),
            idx_k_batch.data(),
            out_batch.data(),
            &cfg,
            cuda_backend).is_ok());
    };

    auto compare_outputs = [&](const std::vector<f32>& ref,
                               const std::vector<f32>& test) -> std::pair<f32, f64> {
        WININFER_CHECK(ref.size() == test.size());
        f32 max_abs = 0.0f;
        f64 dot = 0.0;
        f64 norm_ref = 0.0;
        f64 norm_test = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            WININFER_CHECK(std::isfinite(ref[i]));
            WININFER_CHECK(std::isfinite(test[i]));
            const f32 d = std::fabs(ref[i] - test[i]);
            if (d > max_abs) {
                max_abs = d;
            }
            const f64 rv = static_cast<f64>(ref[i]);
            const f64 tv = static_cast<f64>(test[i]);
            dot += rv * tv;
            norm_ref += rv * rv;
            norm_test += tv * tv;
        }
        const f64 denom = std::sqrt(norm_ref) * std::sqrt(norm_test);
        const f64 cos_sim = (denom > 0.0) ? (dot / denom) : 0.0;
        return {max_abs, cos_sim};
    };

    // a) IndexerBackend::Reference
    IndexerConfig ref_cfg;
    ref_cfg.backend = IndexerBackend::Reference;
    ref_cfg.batch_size = kBatchM;
    std::vector<f32> out_ref;
    run_backend(ref_cfg, nullptr, out_ref, kBatchM);

    // b) IndexerBackend::Avx2
    IndexerConfig avx2_cfg;
    avx2_cfg.backend = IndexerBackend::Avx2;
    avx2_cfg.batch_size = kBatchM;
    std::vector<f32> out_avx2;
    run_backend(avx2_cfg, nullptr, out_avx2, kBatchM);

    const auto [avx2_max_abs, avx2_cos_sim] = compare_outputs(out_ref, out_avx2);
    std::cout << "[INFO] sparse_indexer_equivalence (Avx2 vs Reference)"
              << " max_abs=" << avx2_max_abs
              << " cos_sim=" << avx2_cos_sim << "\n";
    WININFER_CHECK(avx2_max_abs < 1e-4f);
    WININFER_CHECK(avx2_cos_sim > 0.999999);

    // Small batches take the split-row merge path (fewer tasks than workers).
    for (const u32 batch : {1u, 3u, 13u}) {
        std::vector<f32> small_ref;
        std::vector<f32> small_avx2;
        run_backend(ref_cfg, nullptr, small_ref, batch);
        run_backend(avx2_cfg, nullptr, small_avx2, batch);
        const auto [small_max_abs, small_cos_sim] = compare_outputs(small_ref, small_avx2);
        std::cout << "[INFO] sparse_indexer_equivalence (batch=" << batch << ")"
                  << " max_abs=" << small_max_abs
                  << " cos_sim=" << small_cos_sim << "\n";
        WININFER_CHECK(small_max_abs < 1e-4f);
        WININFER_CHECK(small_cos_sim > 0.999999);
    }

    // c) IndexerBackend::Cuda (skip cleanly if WININFER_ENABLE_CUDA is off or unavailable)
#ifdef WININFER_ENABLE_CUDA
    cuda::CudaBackend cuda_backend;
    const Status cuda_init_st = cuda_backend.initialize(0, cuda::CudaBackend::kDefaultWddmVramCapBytes);
    if (cuda_init_st.is_ok() && cuda_backend.is_available()) {
        IndexerConfig cuda_cfg;
        cuda_cfg.backend = IndexerBackend::Cuda;
        cuda_cfg.batch_size = kBatchM;
        cuda_cfg.gpu_budget_mb = 64;
        std::vector<f32> out_cuda;
        run_backend(cuda_cfg, &cuda_backend, out_cuda, kBatchM);

        const auto [cuda_max_abs, cuda_cos_sim] = compare_outputs(out_ref, out_cuda);
        std::cout << "[INFO] sparse_indexer_equivalence (Cuda vs Reference)"
                  << " max_abs=" << cuda_max_abs
                  << " cos_sim=" << cuda_cos_sim << "\n";
        WININFER_CHECK(cuda_max_abs < 1e-4f);
        WININFER_CHECK(cuda_cos_sim > 0.999999);
    } else {
        std::cout << "[SKIP] sparse_indexer_equivalence CUDA check skipped (CUDA unavailable)\n";
    }
#else
    std::cout << "[SKIP] sparse_indexer_equivalence CUDA check skipped (WININFER_ENABLE_CUDA off)\n";
#endif
}

void test_deltanet_mtp_ckpt_parity() {
    using namespace wininfer;
    using namespace wininfer::recurrent;
    cpu::ThreadPool pool(4);
    std::mt19937 rng(4202);
    std::uniform_real_distribution<f32> dist(-0.4f, 0.4f);

    constexpr u32 n_k_heads = 4;
    constexpr u32 n_v_heads = 8;
    constexpr u32 k_dim = 32;
    constexpr u32 v_dim = 32;
    constexpr u32 conv_k = 4;
    constexpr u32 batch_m = 3;
    constexpr u32 key_dim = n_k_heads * k_dim;
    constexpr u32 val_dim = n_v_heads * v_dim;
    constexpr u32 conv_dim = 2u * key_dim + val_dim;
    constexpr u32 qkvz_stride = conv_dim + val_dim;
    constexpr u32 ba_stride = 2u * n_v_heads;

    std::vector<f32> conv1d_w(static_cast<size_t>(conv_dim) * conv_k);
    std::vector<f32> a_log(n_v_heads);
    std::vector<f32> dt_bias(n_v_heads);
    std::vector<f32> norm_w(v_dim);
    for (auto& v : conv1d_w) v = dist(rng);
    for (auto& v : a_log) v = -0.2f + 0.1f * dist(rng);
    for (auto& v : dt_bias) v = dist(rng);
    for (auto& v : norm_w) v = 1.0f + 0.1f * dist(rng);

    DeltaNetParams params{};
    params.num_key_heads = n_k_heads;
    params.num_value_heads = n_v_heads;
    params.key_head_dim = k_dim;
    params.value_head_dim = v_dim;
    params.conv_kernel_dim = conv_k;
    params.rms_norm_eps = 1e-6f;
    params.conv1d_weight = conv1d_w.data();
    params.a_log = a_log.data();
    params.dt_bias = dt_bias.data();
    params.norm_weight = norm_w.data();
    params.a_is_precomputed_neg_exp = true;
    params.gate_is_sigmoid = true;

    DeltaNetLayerState st_seq, st_batch;
    st_seq.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k);
    st_batch.init(n_k_heads, n_v_heads, k_dim, v_dim, conv_k);

    std::vector<f32> qkv_gate(static_cast<size_t>(batch_m) * qkvz_stride);
    std::vector<f32> beta_alpha(static_cast<size_t>(batch_m) * ba_stride);
    for (auto& v : qkv_gate) v = dist(rng);
    for (auto& v : beta_alpha) v = dist(rng);

    std::vector<f32> out_seq(static_cast<size_t>(batch_m) * val_dim, 0.0f);
    std::vector<f32> out_batch(static_cast<size_t>(batch_m) * val_dim, 0.0f);

    struct Ckpt {
        std::vector<f32> conv_buf;
        std::vector<f32> state;
        u32 conv_pos = 0;
        u64 step_count = 0;
    };
    std::vector<Ckpt> ck_seq(batch_m - 1u), ck_batch(batch_m - 1u);
    for (u32 m = 0; m + 1u < batch_m; ++m) {
        ck_seq[m].conv_buf.resize(st_seq.conv_buffer.size());
        ck_seq[m].state.resize(st_seq.recurrent_state.size());
        ck_batch[m].conv_buf.resize(st_batch.conv_buffer.size());
        ck_batch[m].state.resize(st_batch.recurrent_state.size());
    }

    for (u32 m = 0; m < batch_m; ++m) {
        const f32* qkvm = qkv_gate.data() + static_cast<size_t>(m) * qkvz_stride;
        const f32* bam = beta_alpha.data() + static_cast<size_t>(m) * ba_stride;
        WININFER_CHECK(deltanet_step_mt(
            pool, st_seq, params, qkvm, bam + n_v_heads, bam, qkvm + conv_dim,
            out_seq.data() + static_cast<size_t>(m) * val_dim).is_ok());
        if (m + 1u < batch_m) {
            ck_seq[m].conv_buf = st_seq.conv_buffer;
            ck_seq[m].state = st_seq.recurrent_state;
            ck_seq[m].conv_pos = st_seq.conv_pos;
            ck_seq[m].step_count = st_seq.step_count;
        }
    }

    std::vector<DeltaNetCheckpointSink> sinks(batch_m - 1u);
    for (u32 m = 0; m + 1u < batch_m; ++m) {
        sinks[m].conv_buf = ck_batch[m].conv_buf.data();
        sinks[m].state = ck_batch[m].state.data();
        sinks[m].conv_pos = &ck_batch[m].conv_pos;
        sinks[m].step_count = &ck_batch[m].step_count;
    }
    WININFER_CHECK(deltanet_batch_mt(
        pool, params, st_batch, qkv_gate.data(), beta_alpha.data(), batch_m,
        out_batch.data(), DeltaNetBackend::Auto, 16, nullptr, sinks.data()).is_ok());

    auto cmp = [](const std::vector<f32>& a, const std::vector<f32>& b) {
        f32 max_abs = 0.0f;
        f64 dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
            dot += static_cast<f64>(a[i]) * b[i];
            na += static_cast<f64>(a[i]) * a[i];
            nb += static_cast<f64>(b[i]) * b[i];
        }
        const f64 cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
        return std::pair<f32, f64>{max_abs, cos};
    };

    const auto [out_abs, out_cos] = cmp(out_seq, out_batch);
    const auto [st_abs, st_cos] = cmp(st_seq.recurrent_state, st_batch.recurrent_state);
    WININFER_CHECK(out_abs < 1e-5f);
    WININFER_CHECK(out_cos > 0.999999);
    WININFER_CHECK(st_abs < 1e-5f);
    WININFER_CHECK(st_cos > 0.999999);
    WININFER_CHECK(st_seq.conv_pos == st_batch.conv_pos);
    WININFER_CHECK(st_seq.step_count == st_batch.step_count);

    for (u32 m = 0; m + 1u < batch_m; ++m) {
        const auto [cb_abs, cb_cos] = cmp(ck_seq[m].conv_buf, ck_batch[m].conv_buf);
        const auto [cs_abs, cs_cos] = cmp(ck_seq[m].state, ck_batch[m].state);
        WININFER_CHECK(cb_abs < 1e-5f);
        WININFER_CHECK(cs_abs < 1e-5f);
        WININFER_CHECK(cb_cos > 0.999999);
        WININFER_CHECK(cs_cos > 0.999999);
        WININFER_CHECK(ck_seq[m].conv_pos == ck_batch[m].conv_pos);
        WININFER_CHECK(ck_seq[m].step_count == ck_batch[m].step_count);
    }
    std::cout << "[PASS] deltanet_mtp_ckpt_parity (batch_m=3, checkpoints 0 & 1 exact)\n";
}

}  // namespace

int main() {
    test_qwen4_config();
    test_moe_router_and_layer();
    test_deltanet_step();
    test_qwen_sparse_attention();
    test_sparse_attention_prefill_batch_parity();
    test_sparse_attention_decode_split_parity();
    test_bpe_tokenizer();
    test_bpe_pretokenizer_split();
    test_sampler();
    test_real_gguf_shard();
    test_deltanet_mt_parity();
    test_deltanet_batch_parity();
    test_deltanet_chunked_parity();
    test_moe_q4k_fused_parity();
    test_moe_batch_parity();
    test_sparse_attn_kv_hierarchy_parity();
    test_sparse_indexer_equivalence();
    test_deltanet_mtp_ckpt_parity();

    std::cout << "[PASS] wininfer_test_qwen4_arch\n";
    return 0;
}
