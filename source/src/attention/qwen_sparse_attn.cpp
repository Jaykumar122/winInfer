// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/attention/qwen_sparse_attn.hpp"

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/kv/kv_hierarchy.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace wininfer::attention {

namespace {

inline f32 hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

inline f32 dot_f32_avx2(const f32* a, const f32* b, u32 n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    f32 sum = hsum_ps(acc0);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void fmadd_vec_f32_avx2(f32* out, const f32* v, f32 scale, u32 n) noexcept {
    const __m256 v_scale = _mm256_set1_ps(scale);
    u32 i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 o0 = _mm256_loadu_ps(out + i + 0);
        const __m256 o1 = _mm256_loadu_ps(out + i + 8);
        _mm256_storeu_ps(out + i + 0, _mm256_fmadd_ps(_mm256_loadu_ps(v + i + 0), v_scale, o0));
        _mm256_storeu_ps(out + i + 8, _mm256_fmadd_ps(_mm256_loadu_ps(v + i + 8), v_scale, o1));
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 o0 = _mm256_loadu_ps(out + i);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(_mm256_loadu_ps(v + i), v_scale, o0));
    }
    for (; i < n; ++i) {
        out[i] += scale * v[i];
    }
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
    u32 in_indexer_head_dim,
    kv::KvHierarchy* in_hierarchy,
    u32 in_kv_layer_index) {
    if (in_max_seq == 0 || in_num_kv_heads == 0 || in_head_dim == 0) {
        return Status::error(StatusCode::InvalidArgument, "KvCacheLayer::init: dimensions must be non-zero");
    }

    max_seq = in_max_seq;
    num_kv_heads = in_num_kv_heads;
    head_dim = in_head_dim;
    indexer_kv_heads = in_indexer_kv_heads;
    indexer_head_dim = in_indexer_head_dim;
    seq_len = 0;
    hierarchy = in_hierarchy;
    kv_layer_index = in_kv_layer_index;

    if (hierarchy == nullptr) {
        const u64 kv_elems = static_cast<u64>(max_seq) * num_kv_heads * head_dim;
        k_cache.assign(kv_elems, 0.0f);
        v_cache.assign(kv_elems, 0.0f);
    } else {
        k_cache.clear();
        v_cache.clear();
    }

    if (indexer_kv_heads > 0 && indexer_head_dim > 0) {
        const u64 idx_elems = static_cast<u64>(max_seq) * indexer_kv_heads * indexer_head_dim;
        indexer_k_cache.assign(idx_elems, 0.0f);
    } else {
        indexer_k_cache.clear();
    }

    selected_positions_scratch.reserve(max_seq);
    scored_scratch.reserve(max_seq);
    logits_scratch.reserve(max_seq);
    probs_scratch.reserve(max_seq);

    return Status::ok();
}

Status KvCacheLayer::append(const f32* k, const f32* v, const f32* idx_k) {
    if (k == nullptr || v == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "KvCacheLayer::append: null K/V pointer");
    }
    if (seq_len >= max_seq) {
        return Status::error(StatusCode::BoundsError, "KvCacheLayer::append: KV cache capacity exceeded");
    }

    if (hierarchy != nullptr) {
        Status st = hierarchy->append_token(kv_layer_index, seq_len, k, v);
        if (!st.is_ok()) {
            return st;
        }
    } else {
        const u64 kv_stride = static_cast<u64>(num_kv_heads) * head_dim;
        std::memcpy(k_at(seq_len), k, kv_stride * sizeof(f32));
        std::memcpy(v_at(seq_len), v, kv_stride * sizeof(f32));
    }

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
            cpu::rmsnorm_avx2(q_h, params.q_norm_weight, q_h, params.head_dim, params.rms_norm_eps);
        }
        for (u32 h = 0; h < params.num_kv_heads; ++h) {
            f32* k_h = k + static_cast<u64>(h) * params.head_dim;
            cpu::rmsnorm_avx2(k_h, params.k_norm_weight, k_h, params.head_dim, params.rms_norm_eps);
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

    // 4. Determine attended token positions into cache.selected_positions_scratch
    auto& selected_positions = cache.selected_positions_scratch;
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

        auto& scored = cache.scored_scratch;
        scored.resize(active_seq_len);
        for (u32 t = 0; t < active_seq_len; ++t) {
            const f32* ik_t = cache.indexer_k_at(t);
            f32 total_score = 0.0f;
            for (u32 ih = 0; ih < params.indexer_n_heads; ++ih) {
                const u32 ikv = ih / idx_group;
                const f32* iq_h = idx_q + static_cast<u64>(ih) * params.indexer_head_dim;
                const f32* ik_h = ik_t + static_cast<u64>(ikv) * params.indexer_head_dim;
                total_score += dot_f32_avx2(iq_h, ik_h, params.indexer_head_dim) * idx_scale;
            }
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
        const u32 start = active_seq_len - params.indexer_budget;
        selected_positions.resize(params.indexer_budget);
        for (u32 i = 0; i < params.indexer_budget; ++i) {
            selected_positions[i] = start + i;
        }
    }

    const u32 n_selected = static_cast<u32>(selected_positions.size());
    cache.logits_scratch.resize(n_selected);
    cache.probs_scratch.resize(n_selected);
    f32* logits = cache.logits_scratch.data();
    f32* probs = cache.probs_scratch.data();

    // 5. GQA attention + softmax + AVX2 weighted V sum
    if (cache.hierarchy == nullptr) {
        for (u32 h = 0; h < params.num_heads; ++h) {
            const u32 kv_h = h / group_size;
            const f32* q_h = q + static_cast<u64>(h) * params.head_dim;

            for (u32 i = 0; i < n_selected; ++i) {
                const u32 t = selected_positions[i];
                const f32* k_t = cache.k_at(t) + static_cast<u64>(kv_h) * params.head_dim;
                logits[i] = dot_f32_avx2(q_h, k_t, params.head_dim) * attn_scale;
            }

            cpu::softmax_f32(logits, probs, n_selected);

            f32* out_h = out + static_cast<u64>(h) * params.head_dim;
            std::memset(out_h, 0, static_cast<u64>(params.head_dim) * sizeof(f32));

            for (u32 i = 0; i < n_selected; ++i) {
                const u32 t = selected_positions[i];
                const f32* v_t = cache.v_at(t) + static_cast<u64>(kv_h) * params.head_dim;
                fmadd_vec_f32_avx2(out_h, v_t, probs[i], params.head_dim);
            }
        }
    } else if (n_selected > 0) {
        const u32 block_size = cache.hierarchy->block_size_tokens();
        if (block_size == 0) {
            return Status::error(StatusCode::InvalidArgument,
                                 "qwen_sparse_attention_step: invalid KvHierarchy block_size_tokens");
        }

        auto& unique_blocks = cache.block_prefetch_scratch;
        unique_blocks.clear();
        u32 prev_bidx = (std::numeric_limits<u32>::max)();
        for (u32 i = 0; i < n_selected; ++i) {
            const u32 bidx = selected_positions[i] / block_size;
            if (bidx != prev_bidx) {
                unique_blocks.push_back(bidx);
                prev_bidx = bidx;
            }
        }

        st = cache.hierarchy->prefetch_blocks(cache.kv_layer_index, unique_blocks);
        if (!st.is_ok()) {
            return st;
        }

        const u64 kv_stride = static_cast<u64>(params.num_kv_heads) * params.head_dim;
        cache.k_gather_scratch.resize(static_cast<size_t>(n_selected) * kv_stride);
        cache.v_gather_scratch.resize(static_cast<size_t>(n_selected) * kv_stride);
        f32* k_gathered = cache.k_gather_scratch.data();
        f32* v_gathered = cache.v_gather_scratch.data();

        u32 i = 0;
        while (i < n_selected) {
            const u32 bidx = selected_positions[i] / block_size;
            const f32* bk_ptr = nullptr;
            const f32* bv_ptr = nullptr;
            u32 b_tc = 0;
            st = cache.hierarchy->get_block_view(cache.kv_layer_index, bidx, bk_ptr, bv_ptr, b_tc);
            if (!st.is_ok()) {
                return st;
            }
            while (i < n_selected && (selected_positions[i] / block_size) == bidx) {
                const u32 offset = selected_positions[i] % block_size;
                if (offset >= b_tc || bk_ptr == nullptr || bv_ptr == nullptr) {
                    return Status::error(StatusCode::BoundsError,
                                         "qwen_sparse_attention_step: token offset out of block bounds");
                }
                std::memcpy(
                    k_gathered + static_cast<u64>(i) * kv_stride,
                    bk_ptr + static_cast<u64>(offset) * kv_stride,
                    kv_stride * sizeof(f32));
                std::memcpy(
                    v_gathered + static_cast<u64>(i) * kv_stride,
                    bv_ptr + static_cast<u64>(offset) * kv_stride,
                    kv_stride * sizeof(f32));
                ++i;
            }
        }

        for (u32 h = 0; h < params.num_heads; ++h) {
            const u32 kv_h = h / group_size;
            const f32* q_h = q + static_cast<u64>(h) * params.head_dim;
            const u64 head_off = static_cast<u64>(kv_h) * params.head_dim;

            for (u32 j = 0; j < n_selected; ++j) {
                const f32* k_t = k_gathered + static_cast<u64>(j) * kv_stride + head_off;
                logits[j] = dot_f32_avx2(q_h, k_t, params.head_dim) * attn_scale;
            }

            cpu::softmax_f32(logits, probs, n_selected);

            f32* out_h = out + static_cast<u64>(h) * params.head_dim;
            std::memset(out_h, 0, static_cast<u64>(params.head_dim) * sizeof(f32));

            for (u32 j = 0; j < n_selected; ++j) {
                const f32* v_t = v_gathered + static_cast<u64>(j) * kv_stride + head_off;
                fmadd_vec_f32_avx2(out_h, v_t, probs[j], params.head_dim);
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

    cache.q_proj_scratch.resize(q_dim);
    cache.k_proj_scratch.resize(kv_dim);
    cache.v_proj_scratch.resize(kv_dim);
    cache.attn_out_scratch.resize(q_dim);

    f32* q = cache.q_proj_scratch.data();
    f32* k = cache.k_proj_scratch.data();
    f32* v = cache.v_proj_scratch.data();
    f32* attn_out = cache.attn_out_scratch.data();

    Status st = cpu::gemv_quant_avx2(pool, weights.wq_type, weights.wq, hidden_in, q, q_dim, weights.hidden_size);
    if (!st.is_ok()) return st;

    st = cpu::gemv_quant_avx2(pool, weights.wk_type, weights.wk, hidden_in, k, kv_dim, weights.hidden_size);
    if (!st.is_ok()) return st;

    st = cpu::gemv_quant_avx2(pool, weights.wv_type, weights.wv, hidden_in, v, kv_dim, weights.hidden_size);
    if (!st.is_ok()) return st;

    const f32* gate_ptr = nullptr;
    if (weights.w_gate != nullptr) {
        cache.gate_proj_scratch.resize(q_dim);
        st = cpu::gemv_quant_avx2(pool, weights.w_gate_type, weights.w_gate, hidden_in, cache.gate_proj_scratch.data(), q_dim, weights.hidden_size);
        if (!st.is_ok()) return st;
        gate_ptr = cache.gate_proj_scratch.data();
    }

    const f32* idx_q_ptr = nullptr;
    const f32* idx_k_ptr = nullptr;
    if (weights.w_idx_q != nullptr && weights.w_idx_k != nullptr &&
        weights.params.indexer_n_heads > 0 && weights.params.indexer_kv_heads > 0 &&
        weights.params.indexer_head_dim > 0) {
        const u32 iq_dim = weights.params.indexer_n_heads * weights.params.indexer_head_dim;
        const u32 ik_dim = weights.params.indexer_kv_heads * weights.params.indexer_head_dim;
        cache.idx_q_scratch.resize(iq_dim);
        cache.idx_k_scratch.resize(ik_dim);
        st = cpu::gemv_quant_avx2(pool, weights.w_idx_q_type, weights.w_idx_q, hidden_in, cache.idx_q_scratch.data(), iq_dim, weights.hidden_size);
        if (!st.is_ok()) return st;
        st = cpu::gemv_quant_avx2(pool, weights.w_idx_k_type, weights.w_idx_k, hidden_in, cache.idx_k_scratch.data(), ik_dim, weights.hidden_size);
        if (!st.is_ok()) return st;
        idx_q_ptr = cache.idx_q_scratch.data();
        idx_k_ptr = cache.idx_k_scratch.data();
    }

    st = qwen_sparse_attention_step(
        cache,
        weights.params,
        pos,
        q,
        k,
        v,
        gate_ptr,
        idx_q_ptr,
        idx_k_ptr,
        attn_out);
    if (!st.is_ok()) return st;

    return cpu::gemv_quant_avx2(
        pool,
        weights.wo_type,
        weights.wo,
        attn_out,
        hidden_out,
        weights.hidden_size,
        q_dim);
}

}  // namespace wininfer::attention
