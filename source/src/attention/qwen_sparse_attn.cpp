// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/attention/qwen_sparse_attn.hpp"

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace wininfer::attention {

namespace {

inline f32 dot_f32(const f32* a, const f32* b, u32 n) noexcept {
    f32 sum = 0.0f;
    for (u32 i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline f32 sigmoid_scalar(f32 x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

}  // namespace

Status KvCacheLayer::init(
    u32 in_max_seq,
    u32 in_num_kv_heads,
    u32 in_head_dim,
    u32 in_indexer_kv_heads,
    u32 in_indexer_head_dim) {
    if (in_max_seq == 0 || in_num_kv_heads == 0 || in_head_dim == 0) {
        return Status::error(StatusCode::InvalidArgument, "KvCacheLayer::init: dimensions must be non-zero");
    }

    max_seq = in_max_seq;
    num_kv_heads = in_num_kv_heads;
    head_dim = in_head_dim;
    indexer_kv_heads = in_indexer_kv_heads;
    indexer_head_dim = in_indexer_head_dim;
    seq_len = 0;

    const u64 kv_elems = static_cast<u64>(max_seq) * num_kv_heads * head_dim;
    k_cache.assign(kv_elems, 0.0f);
    v_cache.assign(kv_elems, 0.0f);

    if (indexer_kv_heads > 0 && indexer_head_dim > 0) {
        const u64 idx_elems = static_cast<u64>(max_seq) * indexer_kv_heads * indexer_head_dim;
        indexer_k_cache.assign(idx_elems, 0.0f);
    } else {
        indexer_k_cache.clear();
    }

    return Status::ok();
}

Status KvCacheLayer::append(const f32* k, const f32* v, const f32* idx_k) {
    if (k == nullptr || v == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "KvCacheLayer::append: null K/V pointer");
    }
    if (seq_len >= max_seq) {
        return Status::error(StatusCode::BoundsError, "KvCacheLayer::append: KV cache capacity exceeded");
    }

    const u64 kv_stride = static_cast<u64>(num_kv_heads) * head_dim;
    std::memcpy(k_at(seq_len), k, kv_stride * sizeof(f32));
    std::memcpy(v_at(seq_len), v, kv_stride * sizeof(f32));

    if (has_indexer() && idx_k != nullptr) {
        const u64 idx_stride = static_cast<u64>(indexer_kv_heads) * indexer_head_dim;
        std::memcpy(indexer_k_at(seq_len), idx_k, idx_stride * sizeof(f32));
    }

    ++seq_len;
    return Status::ok();
}

Status qwen_sparse_attention_step(
    KvCacheLayer& cache,
    const QwenSparseAttnParams& params,
    u32 pos,
    f32* q,
    f32* k,
    const f32* v,
    const f32* out_gate,
    const f32* idx_q,
    const f32* idx_k,
    f32* out) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "qwen_sparse_attention_step: null pointer");
    }
    if (params.num_heads == 0 || params.num_kv_heads == 0 ||
        (params.num_heads % params.num_kv_heads) != 0 || params.head_dim == 0) {
        return Status::error(StatusCode::InvalidArgument, "qwen_sparse_attention_step: invalid head configuration");
    }
    if (cache.num_kv_heads != params.num_kv_heads || cache.head_dim != params.head_dim) {
        return Status::error(StatusCode::InvalidArgument, "qwen_sparse_attention_step: cache dimensions mismatch");
    }

    // 1. Optional QK-Norm per head
    if (params.apply_qk_norm) {
        for (u32 h = 0; h < params.num_heads; ++h) {
            f32* q_h = q + static_cast<u64>(h) * params.head_dim;
            cpu::rmsnorm_f32(q_h, params.q_norm_weight, q_h, params.head_dim, params.rms_norm_eps);
        }
        for (u32 h = 0; h < params.num_kv_heads; ++h) {
            f32* k_h = k + static_cast<u64>(h) * params.head_dim;
            cpu::rmsnorm_f32(k_h, params.k_norm_weight, k_h, params.head_dim, params.rms_norm_eps);
        }
    }

    // 2. Partial RoPE on Q and K
    if (params.rot_dim > 0) {
        cpu::rope_partial_f32(
            q,
            params.num_heads,
            params.head_dim,
            params.rot_dim,
            pos,
            params.rope_theta,
            params.rope_interleaved);
        cpu::rope_partial_f32(
            k,
            params.num_kv_heads,
            params.head_dim,
            params.rot_dim,
            pos,
            params.rope_theta,
            params.rope_interleaved);
    }

    // 3. Append K, V, and optional indexer K to cache
    Status st = cache.append(k, v, idx_k);
    if (!st.is_ok()) {
        return st;
    }

    const u32 active_seq_len = cache.seq_len;
    const u32 group_size = params.num_heads / params.num_kv_heads;
    const f32 attn_scale = 1.0f / std::sqrt(static_cast<f32>(params.head_dim));

    // 4. Determine attended token positions (full causal when seq_len <= budget,
    //    or indexer-guided top-k sparse mask when seq_len > budget).
    std::vector<u32> selected_positions;
    if (params.indexer_budget == 0 || active_seq_len <= params.indexer_budget) {
        selected_positions.resize(active_seq_len);
        for (u32 t = 0; t < active_seq_len; ++t) {
            selected_positions[t] = t;
        }
    } else if (cache.has_indexer() && idx_q != nullptr &&
               params.indexer_n_heads > 0 && params.indexer_kv_heads > 0 &&
               (params.indexer_n_heads % params.indexer_kv_heads) == 0) {
        const u32 idx_group = params.indexer_n_heads / params.indexer_kv_heads;
        const f32 idx_scale = 1.0f / std::sqrt(static_cast<f32>(params.indexer_head_dim));

        std::vector<std::pair<f32, u32>> scored(active_seq_len);
        for (u32 t = 0; t < active_seq_len; ++t) {
            const f32* ik_t = cache.indexer_k_at(t);
            f32 total_score = 0.0f;
            for (u32 ih = 0; ih < params.indexer_n_heads; ++ih) {
                const u32 ikv = ih / idx_group;
                const f32* iq_h = idx_q + static_cast<u64>(ih) * params.indexer_head_dim;
                const f32* ik_h = ik_t + static_cast<u64>(ikv) * params.indexer_head_dim;
                total_score += dot_f32(iq_h, ik_h, params.indexer_head_dim) * idx_scale;
            }
            // Always prioritize the most recent token so causal self-attention is preserved
            if (t + 1u == active_seq_len) {
                total_score = 1e30f;
            }
            scored[t] = {total_score, t};
        }

        const u32 k_keep = params.indexer_budget;
        std::partial_sort(
            scored.begin(),
            scored.begin() + static_cast<std::ptrdiff_t>(k_keep),
            scored.end(),
            [](const std::pair<f32, u32>& a, const std::pair<f32, u32>& b) {
                if (a.first != b.first) {
                    return a.first > b.first;
                }
                return a.second > b.second;
            });

        selected_positions.resize(k_keep);
        for (u32 i = 0; i < k_keep; ++i) {
            selected_positions[i] = scored[i].second;
        }
        std::sort(selected_positions.begin(), selected_positions.end());
    } else {
        // Fallback sliding window of size indexer_budget when no indexer keys are supplied
        const u32 start = active_seq_len - params.indexer_budget;
        selected_positions.resize(params.indexer_budget);
        for (u32 i = 0; i < params.indexer_budget; ++i) {
            selected_positions[i] = start + i;
        }
    }

    const u32 n_selected = static_cast<u32>(selected_positions.size());
    std::vector<f32> logits(n_selected);
    std::vector<f32> probs(n_selected);

    // 5. GQA attention + softmax + weighted V sum
    for (u32 h = 0; h < params.num_heads; ++h) {
        const u32 kv_h = h / group_size;
        const f32* q_h = q + static_cast<u64>(h) * params.head_dim;

        for (u32 i = 0; i < n_selected; ++i) {
            const u32 t = selected_positions[i];
            const f32* k_t = cache.k_at(t) + static_cast<u64>(kv_h) * params.head_dim;
            logits[i] = dot_f32(q_h, k_t, params.head_dim) * attn_scale;
        }

        cpu::softmax_f32(logits.data(), probs.data(), n_selected);

        f32* out_h = out + static_cast<u64>(h) * params.head_dim;
        std::fill(out_h, out_h + params.head_dim, 0.0f);

        for (u32 i = 0; i < n_selected; ++i) {
            const u32 t = selected_positions[i];
            const f32* v_t = cache.v_at(t) + static_cast<u64>(kv_h) * params.head_dim;
            const f32 p = probs[i];
            for (u32 d = 0; d < params.head_dim; ++d) {
                out_h[d] += p * v_t[d];
            }
        }
    }

    // 6. Optional sigmoid output gate
    if (out_gate != nullptr) {
        const u32 total_dim = params.num_heads * params.head_dim;
        for (u32 i = 0; i < total_dim; ++i) {
            out[i] *= sigmoid_scalar(out_gate[i]);
        }
    }

    return Status::ok();
}

Status qwen_sparse_attention_layer(
    cpu::ThreadPool& pool,
    KvCacheLayer& cache,
    const QwenSparseAttnWeights& weights,
    u32 pos,
    const f32* hidden_in,
    f32* hidden_out) {
    if (hidden_in == nullptr || hidden_out == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "qwen_sparse_attention_layer: null input/output");
    }
    if (weights.wq == nullptr || weights.wk == nullptr ||
        weights.wv == nullptr || weights.wo == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "qwen_sparse_attention_layer: null projection weight");
    }

    const u32 q_dim = weights.params.num_heads * weights.params.head_dim;
    const u32 kv_dim = weights.params.num_kv_heads * weights.params.head_dim;

    std::vector<f32> q(q_dim);
    std::vector<f32> k(kv_dim);
    std::vector<f32> v(kv_dim);
    std::vector<f32> attn_out(q_dim);

    Status st = cpu::gemv_quant_avx2(pool, weights.wq_type, weights.wq, hidden_in, q.data(), q_dim, weights.hidden_size);
    if (!st.is_ok()) return st;

    st = cpu::gemv_quant_avx2(pool, weights.wk_type, weights.wk, hidden_in, k.data(), kv_dim, weights.hidden_size);
    if (!st.is_ok()) return st;

    st = cpu::gemv_quant_avx2(pool, weights.wv_type, weights.wv, hidden_in, v.data(), kv_dim, weights.hidden_size);
    if (!st.is_ok()) return st;

    std::vector<f32> gate_buf;
    const f32* gate_ptr = nullptr;
    if (weights.w_gate != nullptr) {
        gate_buf.resize(q_dim);
        st = cpu::gemv_quant_avx2(pool, weights.w_gate_type, weights.w_gate, hidden_in, gate_buf.data(), q_dim, weights.hidden_size);
        if (!st.is_ok()) return st;
        gate_ptr = gate_buf.data();
    }

    std::vector<f32> idx_q_buf;
    std::vector<f32> idx_k_buf;
    const f32* idx_q_ptr = nullptr;
    const f32* idx_k_ptr = nullptr;
    if (weights.w_idx_q != nullptr && weights.w_idx_k != nullptr &&
        weights.params.indexer_n_heads > 0 && weights.params.indexer_kv_heads > 0 &&
        weights.params.indexer_head_dim > 0) {
        const u32 iq_dim = weights.params.indexer_n_heads * weights.params.indexer_head_dim;
        const u32 ik_dim = weights.params.indexer_kv_heads * weights.params.indexer_head_dim;
        idx_q_buf.resize(iq_dim);
        idx_k_buf.resize(ik_dim);
        st = cpu::gemv_quant_avx2(pool, weights.w_idx_q_type, weights.w_idx_q, hidden_in, idx_q_buf.data(), iq_dim, weights.hidden_size);
        if (!st.is_ok()) return st;
        st = cpu::gemv_quant_avx2(pool, weights.w_idx_k_type, weights.w_idx_k, hidden_in, idx_k_buf.data(), ik_dim, weights.hidden_size);
        if (!st.is_ok()) return st;
        idx_q_ptr = idx_q_buf.data();
        idx_k_ptr = idx_k_buf.data();
    }

    st = qwen_sparse_attention_step(
        cache,
        weights.params,
        pos,
        q.data(),
        k.data(),
        v.data(),
        gate_ptr,
        idx_q_ptr,
        idx_k_ptr,
        attn_out.data());
    if (!st.is_ok()) return st;

    return cpu::gemv_quant_avx2(
        pool,
        weights.wo_type,
        weights.wo,
        attn_out.data(),
        hidden_out,
        weights.hidden_size,
        q_dim);
}

}  // namespace wininfer::attention
