// WinInfer Campaign 017: DFlash2 Draft Operators (Scalar Reference + AVX2)

#include "wininfer/dflash2/dflash2_ops.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace wininfer::dflash2 {

namespace {

inline f32 hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

}  // namespace

Status dynamic_grouped_conv2_scalar(
    const f32* x,
    const f32* conv_base,
    const f32* dyn_delta,
    DynamicConvState& state,
    f32* out,
    u32 seq_len,
    u32 hidden_size,
    u32 group_size) {
    if (seq_len == 0 || hidden_size == 0) {
        return Status::ok();
    }
    if (x == nullptr || conv_base == nullptr || dyn_delta == nullptr || out == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "dynamic_grouped_conv2_scalar: null pointer");
    }
    if (group_size == 0 || (hidden_size % group_size) != 0) {
        return Status::error(StatusCode::InvalidArgument, "dynamic_grouped_conv2_scalar: invalid group_size");
    }
    if (state.prev_x.size() != hidden_size) {
        state.reset(hidden_size);
    }

    const u32 num_groups = hidden_size / group_size;
    for (u32 t = 0; t < seq_len; ++t) {
        const f32* xt = x + static_cast<size_t>(t) * hidden_size;
        const f32* prev = (t == 0) ? state.prev_x.data() : (x + static_cast<size_t>(t - 1) * hidden_size);
        const f32* dt = dyn_delta + static_cast<size_t>(t) * (static_cast<size_t>(num_groups) * 2u);
        f32* ot = out + static_cast<size_t>(t) * hidden_size;

        for (u32 g = 0; g < num_groups; ++g) {
            const f32 d0 = dt[g * 2u + 0u];
            const f32 d1 = dt[g * 2u + 1u];
            const u32 c0 = g * group_size;
            for (u32 i = 0; i < group_size; ++i) {
                const u32 c = c0 + i;
                // conv_base layout: [hidden_size, tap(2), slot(2)] -> slot 0 holds static tap weight.
                const f32 w0 = conv_base[static_cast<size_t>(c) * 4u + 0u] + d0;
                const f32 w1 = conv_base[static_cast<size_t>(c) * 4u + 2u] + d1;
                ot[c] = w0 * xt[c] + w1 * prev[c];
            }
        }
    }

    // Update persistent causal history to the last token in the block.
    const f32* last_x = x + static_cast<size_t>(seq_len - 1) * hidden_size;
    std::memcpy(state.prev_x.data(), last_x, static_cast<size_t>(hidden_size) * sizeof(f32));
    return Status::ok();
}

Status dynamic_grouped_conv2_avx2(
    const f32* x,
    const f32* conv_base,
    const f32* dyn_delta,
    DynamicConvState& state,
    f32* out,
    u32 seq_len,
    u32 hidden_size,
    u32 group_size) {
    if (seq_len == 0 || hidden_size == 0) {
        return Status::ok();
    }
    if (x == nullptr || conv_base == nullptr || dyn_delta == nullptr || out == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "dynamic_grouped_conv2_avx2: null pointer");
    }
    if (group_size == 0 || (hidden_size % group_size) != 0) {
        return Status::error(StatusCode::InvalidArgument, "dynamic_grouped_conv2_avx2: invalid group_size");
    }
    if (state.prev_x.size() != hidden_size) {
        state.reset(hidden_size);
    }

    const u32 num_groups = hidden_size / group_size;
    for (u32 t = 0; t < seq_len; ++t) {
        const f32* xt = x + static_cast<size_t>(t) * hidden_size;
        const f32* prev = (t == 0) ? state.prev_x.data() : (x + static_cast<size_t>(t - 1) * hidden_size);
        const f32* dt = dyn_delta + static_cast<size_t>(t) * (static_cast<size_t>(num_groups) * 2u);
        f32* ot = out + static_cast<size_t>(t) * hidden_size;

        for (u32 g = 0; g < num_groups; ++g) {
            const f32 d0 = dt[g * 2u + 0u];
            const f32 d1 = dt[g * 2u + 1u];
            const __m256 vd0 = _mm256_set1_ps(d0);
            const __m256 vd1 = _mm256_set1_ps(d1);
            const u32 c0 = g * group_size;
            u32 i = 0;
            for (; i + 8u <= group_size; i += 8u) {
                const u32 c = c0 + i;
                const f32* cb = conv_base + static_cast<size_t>(c) * 4u;
                const __m256 wb0 = _mm256_setr_ps(
                    cb[0], cb[4], cb[8], cb[12], cb[16], cb[20], cb[24], cb[28]);
                const __m256 wb1 = _mm256_setr_ps(
                    cb[2], cb[6], cb[10], cb[14], cb[18], cb[22], cb[26], cb[30]);
                const __m256 vx = _mm256_loadu_ps(xt + c);
                const __m256 vp = _mm256_loadu_ps(prev + c);
                const __m256 w0 = _mm256_add_ps(wb0, vd0);
                const __m256 w1 = _mm256_add_ps(wb1, vd1);
                const __m256 res = _mm256_fmadd_ps(w0, vx, _mm256_mul_ps(w1, vp));
                _mm256_storeu_ps(ot + c, res);
            }
            for (; i < group_size; ++i) {
                const u32 c = c0 + i;
                const f32 w0 = conv_base[static_cast<size_t>(c) * 4u + 0u] + d0;
                const f32 w1 = conv_base[static_cast<size_t>(c) * 4u + 2u] + d1;
                ot[c] = w0 * xt[c] + w1 * prev[c];
            }
        }
    }

    const f32* last_x = x + static_cast<size_t>(seq_len - 1) * hidden_size;
    std::memcpy(state.prev_x.data(), last_x, static_cast<size_t>(hidden_size) * sizeof(f32));
    return Status::ok();
}

void select_top_k_exact(
    const f32* logits,
    u32 vocab_size,
    u32 top_k,
    u32* out_ids,
    f32* out_scores) {
    const u32 k = (std::min)(top_k, vocab_size);
    for (u32 j = 0; j < k; ++j) {
        out_ids[j] = 0u;
        out_scores[j] = -std::numeric_limits<f32>::infinity();
    }
    for (u32 v = 0; v < vocab_size; ++v) {
        const f32 s = logits[v];
        if (k == 0 || s < out_scores[k - 1u] || (s == out_scores[k - 1u] && v >= out_ids[k - 1u])) {
            continue;
        }
        u32 pos = k - 1u;
        while (pos > 0u && (s > out_scores[pos - 1u] || (s == out_scores[pos - 1u] && v < out_ids[pos - 1u]))) {
            out_scores[pos] = out_scores[pos - 1u];
            out_ids[pos] = out_ids[pos - 1u];
            --pos;
        }
        out_scores[pos] = s;
        out_ids[pos] = v;
    }
}

f32 selector_pair_score_scalar(
    const f32* pred_vec,
    const f32* succ_vec,
    const f32* gate,
    u32 rank) {
    f32 sum = 0.0f;
    for (u32 r = 0; r < rank; ++r) {
        sum += pred_vec[r] * gate[r] * succ_vec[r];
    }
    return sum;
}

f32 selector_pair_score_avx2(
    const f32* pred_vec,
    const f32* succ_vec,
    const f32* gate,
    u32 rank) {
    __m256 acc = _mm256_setzero_ps();
    u32 r = 0;
    for (; r + 8u <= rank; r += 8u) {
        const __m256 vp = _mm256_loadu_ps(pred_vec + r);
        const __m256 vs = _mm256_loadu_ps(succ_vec + r);
        const __m256 vg = _mm256_loadu_ps(gate + r);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(vp, vg), vs, acc);
    }
    f32 sum = hsum_ps(acc);
    for (; r < rank; ++r) {
        sum += pred_vec[r] * gate[r] * succ_vec[r];
    }
    return sum;
}

Status selector_viterbi_dp(
    u32 num_proposals,
    u32 top_k,
    u32 rank,
    const u32* cand_ids,
    const f32* unary_scores,
    const f32* anchor_pred_vec,
    const f32* pred_vecs,
    const f32* succ_vecs,
    const f32* gates,
    f32 pair_weight,
    bool use_avx2,
    u32* out_path) {
    if (num_proposals == 0) {
        return Status::ok();
    }
    if (top_k == 0 || rank == 0 || cand_ids == nullptr || unary_scores == nullptr ||
        anchor_pred_vec == nullptr || pred_vecs == nullptr || succ_vecs == nullptr ||
        gates == nullptr || out_path == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "selector_viterbi_dp: invalid argument");
    }

    auto score_fn = use_avx2 ? selector_pair_score_avx2 : selector_pair_score_scalar;
    const size_t stride_pos = static_cast<size_t>(top_k) * rank;

    std::vector<f32> dp_prev(top_k, 0.0f);
    std::vector<f32> dp_curr(top_k, 0.0f);
    std::vector<u32> backptr(static_cast<size_t>(num_proposals) * top_k, 0u);

    // Position 0: transitions from verified anchor.
    for (u32 j = 0; j < top_k; ++j) {
        const f32 pair_s = score_fn(anchor_pred_vec, succ_vecs + static_cast<size_t>(j) * rank, gates, rank);
        dp_prev[j] = unary_scores[j] + pair_weight * pair_s;
    }

    // Positions 1..num_proposals-1.
    for (u32 p = 1; p < num_proposals; ++p) {
        const f32* gate_p = gates + static_cast<size_t>(p) * rank;
        const f32* pred_p = pred_vecs + static_cast<size_t>(p - 1) * stride_pos;
        const f32* succ_p = succ_vecs + static_cast<size_t>(p) * stride_pos;
        const f32* unary_p = unary_scores + static_cast<size_t>(p) * top_k;

        for (u32 j = 0; j < top_k; ++j) {
            f32 best = -std::numeric_limits<f32>::infinity();
            u32 best_i = 0u;
            const f32* sv = succ_p + static_cast<size_t>(j) * rank;
            for (u32 i = 0; i < top_k; ++i) {
                const f32 s = dp_prev[i] + pair_weight * score_fn(pred_p + static_cast<size_t>(i) * rank, sv, gate_p, rank);
                if (s > best) {
                    best = s;
                    best_i = i;
                }
            }
            dp_curr[j] = unary_p[j] + best;
            backptr[static_cast<size_t>(p) * top_k + j] = best_i;
        }
        dp_prev.swap(dp_curr);
    }

    // Backtrack highest-scoring path.
    u32 best_last = 0u;
    f32 best_val = dp_prev[0];
    for (u32 j = 1; j < top_k; ++j) {
        if (dp_prev[j] > best_val) {
            best_val = dp_prev[j];
            best_last = j;
        }
    }

    u32 idx = best_last;
    for (i32 p = static_cast<i32>(num_proposals) - 1; p >= 0; --p) {
        out_path[p] = cand_ids[static_cast<size_t>(p) * top_k + idx];
        if (p > 0) {
            idx = backptr[static_cast<size_t>(p) * top_k + idx];
        }
    }
    return Status::ok();
}

// ============================================================================
// Campaign 019: Reference-faithful sgl-project/sglang@c19e9c7d implementations
// ============================================================================

Status conv_prepare_block_scalar(
    const f32* coeffs,
    const f32* x,
    const f32* base_side0,
    f32* out,
    f32* out_d1,
    u32 seq_len,
    u32 block_size,
    u32 hidden_size,
    u32 num_groups,
    u32 taps) {
    if (seq_len == 0 || hidden_size == 0) return Status::ok();
    if (!coeffs || !x || !base_side0 || !out || !out_d1 ||
        block_size == 0 || num_groups == 0 || (hidden_size % num_groups) != 0 || taps == 0) {
        return Status::error(StatusCode::InvalidArgument, "conv_prepare_block_scalar: invalid args");
    }
    const u32 gs = hidden_size / num_groups;
    const u32 nc = 2u * taps * num_groups;
    for (u32 t = 0; t < seq_len; ++t) {
        const u32 pos = t % block_size;
        const f32* ct = coeffs + static_cast<size_t>(t) * nc;
        f32* ot = out + static_cast<size_t>(t) * hidden_size;
        f32* d1t = out_d1 + static_cast<size_t>(t) * (static_cast<size_t>(taps) * num_groups);
        std::memset(ot, 0, static_cast<size_t>(hidden_size) * sizeof(f32));
        for (u32 j = 0; j < taps; ++j) {
            const f32* d0j = ct + static_cast<size_t>(j) * num_groups;
            const f32* d1j = ct + static_cast<size_t>(taps + j) * num_groups;
            std::memcpy(d1t + static_cast<size_t>(j) * num_groups, d1j, static_cast<size_t>(num_groups) * sizeof(f32));
            if (pos < j) continue;
            const f32* xj = x + static_cast<size_t>(t - j) * hidden_size;
            const f32* bj = base_side0 + static_cast<size_t>(j) * hidden_size;
            for (u32 g = 0; g < num_groups; ++g) {
                const f32 d0 = d0j[g];
                const u32 c0 = g * gs;
                for (u32 i = 0; i < gs; ++i) {
                    const u32 c = c0 + i;
                    ot[c] += (bj[c] + d0) * xj[c];
                }
            }
        }
    }
    return Status::ok();
}

Status conv_prepare_block_avx2(
    const f32* coeffs,
    const f32* x,
    const f32* base_side0,
    f32* out,
    f32* out_d1,
    u32 seq_len,
    u32 block_size,
    u32 hidden_size,
    u32 num_groups,
    u32 taps) {
    if (seq_len == 0 || hidden_size == 0) return Status::ok();
    if (!coeffs || !x || !base_side0 || !out || !out_d1 ||
        block_size == 0 || num_groups == 0 || (hidden_size % num_groups) != 0 || taps == 0) {
        return Status::error(StatusCode::InvalidArgument, "conv_prepare_block_avx2: invalid args");
    }
    const u32 gs = hidden_size / num_groups;
    const u32 nc = 2u * taps * num_groups;
    for (u32 t = 0; t < seq_len; ++t) {
        const u32 pos = t % block_size;
        const f32* ct = coeffs + static_cast<size_t>(t) * nc;
        f32* ot = out + static_cast<size_t>(t) * hidden_size;
        f32* d1t = out_d1 + static_cast<size_t>(t) * (static_cast<size_t>(taps) * num_groups);
        std::memset(ot, 0, static_cast<size_t>(hidden_size) * sizeof(f32));
        for (u32 j = 0; j < taps; ++j) {
            const f32* d0j = ct + static_cast<size_t>(j) * num_groups;
            const f32* d1j = ct + static_cast<size_t>(taps + j) * num_groups;
            std::memcpy(d1t + static_cast<size_t>(j) * num_groups, d1j, static_cast<size_t>(num_groups) * sizeof(f32));
            if (pos < j) continue;
            const f32* xj = x + static_cast<size_t>(t - j) * hidden_size;
            const f32* bj = base_side0 + static_cast<size_t>(j) * hidden_size;
            for (u32 g = 0; g < num_groups; ++g) {
                const __m256 vd0 = _mm256_set1_ps(d0j[g]);
                const u32 c0 = g * gs;
                u32 i = 0;
                for (; i + 8u <= gs; i += 8u) {
                    const u32 c = c0 + i;
                    const __m256 coef = _mm256_add_ps(_mm256_loadu_ps(bj + c), vd0);
                    const __m256 acc = _mm256_fmadd_ps(coef, _mm256_loadu_ps(xj + c), _mm256_loadu_ps(ot + c));
                    _mm256_storeu_ps(ot + c, acc);
                }
                for (; i < gs; ++i) {
                    const u32 c = c0 + i;
                    ot[c] += (bj[c] + d0j[g]) * xj[c];
                }
            }
        }
    }
    return Status::ok();
}

Status conv_finish_add_rmsnorm_block(
    const f32* sublayer_out,
    const f32* d1,
    const f32* base_side1,
    const f32* residual,
    const f32* norm_weight,
    f32 eps,
    f32* out_norm,
    f32* out_residual,
    u32 seq_len,
    u32 block_size,
    u32 hidden_size,
    u32 num_groups,
    u32 taps) {
    if (seq_len == 0 || hidden_size == 0) return Status::ok();
    if (!sublayer_out || !d1 || !base_side1 || !residual || !norm_weight || !out_norm || !out_residual ||
        block_size == 0 || num_groups == 0 || (hidden_size % num_groups) != 0 || taps == 0) {
        return Status::error(StatusCode::InvalidArgument, "conv_finish_add_rmsnorm_block: invalid args");
    }
    const u32 gs = hidden_size / num_groups;
    for (u32 t = 0; t < seq_len; ++t) {
        const u32 pos = t % block_size;
        const f32* dt = d1 + static_cast<size_t>(t) * (static_cast<size_t>(taps) * num_groups);
        const f32* rt = residual + static_cast<size_t>(t) * hidden_size;
        f32* rot = out_residual + static_cast<size_t>(t) * hidden_size;
        f32* ont = out_norm + static_cast<size_t>(t) * hidden_size;
        std::memcpy(rot, rt, static_cast<size_t>(hidden_size) * sizeof(f32));
        for (u32 j = 0; j < taps; ++j) {
            if (pos < j) continue;
            const f32* dj = dt + static_cast<size_t>(j) * num_groups;
            const f32* sj = sublayer_out + static_cast<size_t>(t - j) * hidden_size;
            const f32* bj = base_side1 + static_cast<size_t>(j) * hidden_size;
            for (u32 g = 0; g < num_groups; ++g) {
                const f32 dv = dj[g];
                const u32 c0 = g * gs;
                for (u32 i = 0; i < gs; ++i) {
                    const u32 c = c0 + i;
                    rot[c] += (bj[c] + dv) * sj[c];
                }
            }
        }
        f64 ss = 0.0;
        for (u32 c = 0; c < hidden_size; ++c) {
            ss += static_cast<f64>(rot[c]) * static_cast<f64>(rot[c]);
        }
        const f32 rstd = 1.0f / std::sqrt(static_cast<f32>(ss / static_cast<f64>(hidden_size)) + eps);
        for (u32 c = 0; c < hidden_size; ++c) {
            ont[c] = rot[c] * rstd * norm_weight[c];
        }
    }
    return Status::ok();
}

Status selector_greedy_walk(
    u32 num_proposals,
    u32 top_k,
    u32 rank,
    const u32* cand_ids,
    const f32* unary_logits,
    const f32* anchor_pred_vec,
    const f32* pred_vecs,
    const f32* succ_vecs,
    const f32* hidden_proj,
    bool use_avx2,
    u32* out_path,
    u32* out_indices) {
    if (num_proposals == 0) return Status::ok();
    if (top_k == 0 || rank == 0 || !cand_ids || !unary_logits || !anchor_pred_vec ||
        !pred_vecs || !succ_vecs || !hidden_proj || !out_path) {
        return Status::error(StatusCode::InvalidArgument, "selector_greedy_walk: invalid args");
    }
    auto score_fn = use_avx2 ? selector_pair_score_avx2 : selector_pair_score_scalar;
    const size_t stride_pos = static_cast<size_t>(top_k) * rank;

    u32 prev_idx = 0u;
    for (u32 e = 0; e < num_proposals; ++e) {
        const f32* pred_v = (e == 0u)
            ? anchor_pred_vec
            : (pred_vecs + static_cast<size_t>(e - 1u) * stride_pos + static_cast<size_t>(prev_idx) * rank);
        const f32* gate_e = hidden_proj + static_cast<size_t>(e) * rank;
        const f32* succ_e = succ_vecs + static_cast<size_t>(e) * stride_pos;
        const f32* unary_e = unary_logits + static_cast<size_t>(e) * top_k;

        u32 best_c = 0u;
        f32 best_s = -std::numeric_limits<f32>::infinity();
        for (u32 c = 0; c < top_k; ++c) {
            const f32 s = unary_e[c] + score_fn(pred_v, succ_e + static_cast<size_t>(c) * rank, gate_e, rank);
            if (s > best_s) {
                best_s = s;
                best_c = c;
            }
        }
        prev_idx = best_c;
        out_path[e] = cand_ids[static_cast<size_t>(e) * top_k + best_c];
        if (out_indices) out_indices[e] = best_c;
    }
    return Status::ok();
}

}  // namespace wininfer::dflash2
