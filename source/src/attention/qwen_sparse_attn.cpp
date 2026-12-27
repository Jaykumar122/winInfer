// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/attention/qwen_sparse_attn.hpp"

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cuda/cuda_backend.hpp"
#include "wininfer/kv/kv_hierarchy.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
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

inline __m256 fast_exp_ps_qsa(__m256 x) noexcept {
    const __m256 clamp_lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 clamp_hi = _mm256_set1_ps(88.3762626647949f);
    x = _mm256_max_ps(_mm256_min_ps(x, clamp_hi), clamp_lo);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 fx = _mm256_round_ps(
        _mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, ln2_hi, x);
    x = _mm256_fnmadd_ps(fx, ln2_lo, x);
    const __m256 c5 = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 c4 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 c3 = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 c2 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 c1 = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 y = _mm256_fmadd_ps(c5, x, c4);
    y = _mm256_fmadd_ps(y, x, c3);
    y = _mm256_fmadd_ps(y, x, c2);
    y = _mm256_fmadd_ps(y, x, c1);
    y = _mm256_fmadd_ps(y, x, half);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, one));
    const __m256i k = _mm256_cvtps_epi32(fx);
    const __m256 pow2k = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(y, pow2k);
}

inline f32 fast_exp_scalar_qsa(f32 x) noexcept {
    return _mm_cvtss_f32(_mm256_castps256_ps128(fast_exp_ps_qsa(_mm256_set1_ps(x))));
}

inline void fast_sigmoid_mul_avx2(f32* out, const f32* gate, f32 inv, u32 n) noexcept {
    const __m256 v_inv = _mm256_set1_ps(inv);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_neg = _mm256_set1_ps(-1.0f);
    u32 d = 0;
    for (; d + 8u <= n; d += 8u) {
        const __m256 g = _mm256_mul_ps(_mm256_loadu_ps(gate + d), v_neg);
        const __m256 sig = _mm256_div_ps(v_inv, _mm256_add_ps(v_one, fast_exp_ps_qsa(g)));
        _mm256_storeu_ps(out + d, _mm256_mul_ps(_mm256_loadu_ps(out + d), sig));
    }
    for (; d < n; ++d) {
        out[d] *= inv * sigmoid_scalar(gate[d]);
    }
}

inline void dot_4q_k_avx2(
    const f32* q0, const f32* q1, const f32* q2, const f32* q3,
    const f32* k, u32 n, f32 scale,
    f32& out0, f32& out1, f32& out2, f32& out3) noexcept {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 vk = _mm256_loadu_ps(k + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + i), vk, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + i), vk, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + i), vk, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + i), vk, a3);
    }
    f32 s0 = hsum_ps(a0), s1 = hsum_ps(a1), s2 = hsum_ps(a2), s3 = hsum_ps(a3);
    for (; i < n; ++i) {
        const f32 kv = k[i];
        s0 += q0[i] * kv;
        s1 += q1[i] * kv;
        s2 += q2[i] * kv;
        s3 += q3[i] * kv;
    }
    out0 = s0 * scale;
    out1 = s1 * scale;
    out2 = s2 * scale;
    out3 = s3 * scale;
}

inline void fmadd_4out_v_avx2(
    f32* o0, f32* o1, f32* o2, f32* o3,
    const f32* v, f32 w0, f32 w1, f32 w2, f32 w3, u32 n) noexcept {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    u32 i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 vv = _mm256_loadu_ps(v + i);
        _mm256_storeu_ps(o0 + i, _mm256_fmadd_ps(vv, vw0, _mm256_loadu_ps(o0 + i)));
        _mm256_storeu_ps(o1 + i, _mm256_fmadd_ps(vv, vw1, _mm256_loadu_ps(o1 + i)));
        _mm256_storeu_ps(o2 + i, _mm256_fmadd_ps(vv, vw2, _mm256_loadu_ps(o2 + i)));
        _mm256_storeu_ps(o3 + i, _mm256_fmadd_ps(vv, vw3, _mm256_loadu_ps(o3 + i)));
    }
    for (; i < n; ++i) {
        const f32 vv = v[i];
        o0[i] += w0 * vv;
        o1[i] += w1 * vv;
        o2[i] += w2 * vv;
        o3[i] += w3 * vv;
    }
}

inline void apply_rope_partial_strided_f32(
    f32* data,
    u64 num_heads,
    u64 head_stride,
    u64 head_dim,
    u64 rot_dim,
    u64 pos,
    f32 theta_base,
    bool interleaved) noexcept {
    if (rot_dim == 0 || head_dim == 0 || num_heads == 0) {
        return;
    }
    const u64 active_rot = (std::min)(rot_dim, head_dim);
    const u64 half = active_rot / 2;
    const f64 pos_f = static_cast<f64>(pos);
    const f64 base_f = static_cast<f64>(theta_base);
    const f64 rot_f = static_cast<f64>(active_rot);

    for (u64 i = 0; i < half; ++i) {
        const f64 exponent = static_cast<f64>(2 * i) / rot_f;
        const f64 freq = 1.0 / std::pow(base_f, exponent);
        const f64 angle = pos_f * freq;
        const f32 c = static_cast<f32>(std::cos(angle));
        const f32 s = static_cast<f32>(std::sin(angle));

        for (u64 h = 0; h < num_heads; ++h) {
            f32* head_ptr = data + h * head_stride;
            if (!interleaved) {
                const f32 x0 = head_ptr[i];
                const f32 x1 = head_ptr[i + half];
                head_ptr[i]        = x0 * c - x1 * s;
                head_ptr[i + half] = x0 * s + x1 * c;
            } else {
                const f32 x0 = head_ptr[2 * i];
                const f32 x1 = head_ptr[2 * i + 1];
                head_ptr[2 * i]     = x0 * c - x1 * s;
                head_ptr[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

constexpr u32 kQueryBlock = 8u;  // one bit per query in the union mask
constexpr u32 kRowTile = 64u;

inline __m128 hsum4_ps(__m256 a, __m256 b, __m256 c, __m256 d) noexcept {
    const __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
    return _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
}

// Four queries against two K rows: 8 FMAs per 6 loads, so the FMA ports are the limit.
inline void dot_4q_2k_avx2(
    const f32* q0, const f32* q1, const f32* q2, const f32* q3,
    const f32* k0, const f32* k1, u32 n, f32 scale,
    f32* out_k0, f32* out_k1) noexcept {  // out_k*: 4 values, one per query
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    u32 i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 va = _mm256_loadu_ps(k0 + i);
        const __m256 vb = _mm256_loadu_ps(k1 + i);
        __m256 q = _mm256_loadu_ps(q0 + i);
        a0 = _mm256_fmadd_ps(q, va, a0);
        b0 = _mm256_fmadd_ps(q, vb, b0);
        q = _mm256_loadu_ps(q1 + i);
        a1 = _mm256_fmadd_ps(q, va, a1);
        b1 = _mm256_fmadd_ps(q, vb, b1);
        q = _mm256_loadu_ps(q2 + i);
        a2 = _mm256_fmadd_ps(q, va, a2);
        b2 = _mm256_fmadd_ps(q, vb, b2);
        q = _mm256_loadu_ps(q3 + i);
        a3 = _mm256_fmadd_ps(q, va, a3);
        b3 = _mm256_fmadd_ps(q, vb, b3);
    }
    alignas(16) f32 sa[4];
    alignas(16) f32 sb[4];
    _mm_store_ps(sa, hsum4_ps(a0, a1, a2, a3));
    _mm_store_ps(sb, hsum4_ps(b0, b1, b2, b3));
    const f32* qs[4] = {q0, q1, q2, q3};
    for (u32 c = 0; c < 4u; ++c) {
        for (u32 t = i; t < n; ++t) {
            sa[c] += qs[c][t] * k0[t];
            sb[c] += qs[c][t] * k1[t];
        }
        out_k0[c] = sa[c] * scale;
        out_k1[c] = sb[c] * scale;
    }
}

// Adds four weighted V rows into two outputs with one load and store of each output.
inline void fmadd_2out_4v_avx2(
    f32* o0, f32* o1, const f32* const* v, const f32* w0, const f32* w1, u32 n) noexcept {
    const __m256 a0 = _mm256_broadcast_ss(w0 + 0), a1 = _mm256_broadcast_ss(w0 + 1);
    const __m256 a2 = _mm256_broadcast_ss(w0 + 2), a3 = _mm256_broadcast_ss(w0 + 3);
    const __m256 b0 = _mm256_broadcast_ss(w1 + 0), b1 = _mm256_broadcast_ss(w1 + 1);
    const __m256 b2 = _mm256_broadcast_ss(w1 + 2), b3 = _mm256_broadcast_ss(w1 + 3);
    u32 i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 x0 = _mm256_loadu_ps(v[0] + i);
        const __m256 x1 = _mm256_loadu_ps(v[1] + i);
        const __m256 x2 = _mm256_loadu_ps(v[2] + i);
        const __m256 x3 = _mm256_loadu_ps(v[3] + i);
        __m256 s0 = _mm256_fmadd_ps(x0, a0, _mm256_loadu_ps(o0 + i));
        __m256 s1 = _mm256_fmadd_ps(x0, b0, _mm256_loadu_ps(o1 + i));
        s0 = _mm256_fmadd_ps(x1, a1, s0);
        s1 = _mm256_fmadd_ps(x1, b1, s1);
        s0 = _mm256_fmadd_ps(x2, a2, s0);
        s1 = _mm256_fmadd_ps(x2, b2, s1);
        s0 = _mm256_fmadd_ps(x3, a3, s0);
        s1 = _mm256_fmadd_ps(x3, b3, s1);
        _mm256_storeu_ps(o0 + i, s0);
        _mm256_storeu_ps(o1 + i, s1);
    }
    for (; i < n; ++i) {
        for (u32 r = 0; r < 4u; ++r) {
            o0[i] += w0[r] * v[r][i];
            o1[i] += w1[r] * v[r][i];
        }
    }
}

// The `budget` highest-scoring positions in [0, n), ascending. The newest position is always
// kept; ties go to the later position.
void select_top_positions(const f32* scores, u32 n, u32 budget, std::vector<u32>& out) {
    out.clear();
    out.reserve(budget);
    if (budget > 1u) {
        thread_local std::vector<f32> ranked;
        ranked.assign(scores, scores + (n - 1u));
        const u32 want = budget - 1u;
        std::nth_element(ranked.begin(), ranked.begin() + (want - 1u), ranked.end(),
                         [](f32 a, f32 b) { return a > b; });
        const f32 threshold = ranked[want - 1u];
        u32 above = 0;
        u32 equal = 0;
        for (u32 t = 0; t + 1u < n; ++t) {
            above += scores[t] > threshold ? 1u : 0u;
            equal += scores[t] == threshold ? 1u : 0u;
        }
        u32 skip_equal = equal - (std::min)(equal, want - above);
        for (u32 t = 0; t + 1u < n; ++t) {
            if (scores[t] > threshold) {
                out.push_back(t);
            } else if (scores[t] == threshold) {
                if (skip_equal > 0u) {
                    --skip_equal;
                } else {
                    out.push_back(t);
                }
            }
        }
    }
    out.push_back(n - 1u);
}

// Attends one KV head of a query block over union rows [i_begin, i_end). Leaves the unnormalised
// weighted V sums in `out`, with each query head's softmax max and denominator.
void accumulate_shared_rows(
    const KvCacheLayer& cache,
    u32 hdim,
    u32 group_size,
    f32 attn_scale,
    u32 n_queries,
    const f32* const* q_ptrs,  // n_queries * group_size
    f32* const* out_ptrs,      // n_queries * group_size
    const u32* positions,
    const u8* masks,
    u32 i_begin,
    u32 i_end,
    u64 head_off,
    f32* row_max,
    f32* row_sum) noexcept {
    const u32 nq = n_queries * group_size;
    const f32 neg_inf = -std::numeric_limits<f32>::infinity();
    alignas(32) f32 tile[kQueryBlock * 16u][kRowTile];

    for (u32 qi = 0; qi < nq; ++qi) {
        row_max[qi] = neg_inf;
        row_sum[qi] = 0.0f;
        std::memset(out_ptrs[qi], 0, static_cast<size_t>(hdim) * sizeof(f32));
    }

    for (u32 i0 = i_begin; i0 < i_end; i0 += kRowTile) {
        const u32 cnt = (std::min)(kRowTile, i_end - i0);
        const u32 cnt8 = (cnt + 7u) & ~7u;

        for (u32 j = 0; j < cnt; j += 2u) {
            const u32 j1 = (j + 1u < cnt) ? j + 1u : j;
            const u32 bits0 = masks[i0 + j];
            const u32 bits1 = masks[i0 + j1];
            const f32* k0 = cache.k_at(positions[i0 + j]) + head_off;
            const f32* k1 = cache.k_at(positions[i0 + j1]) + head_off;
            for (u32 m = 0; m < n_queries; ++m) {
                const u32 base = m * group_size;
                const u32 bit = 1u << m;
                if (((bits0 | bits1) & bit) != 0u) {
                    u32 g = 0;
                    for (; g + 4u <= group_size; g += 4u) {
                        const u32 qi = base + g;
                        f32 r0[4];
                        f32 r1[4];
                        dot_4q_2k_avx2(q_ptrs[qi], q_ptrs[qi + 1u], q_ptrs[qi + 2u], q_ptrs[qi + 3u],
                                       k0, k1, hdim, attn_scale, r0, r1);
                        for (u32 c = 0; c < 4u; ++c) {
                            tile[qi + c][j] = r0[c];
                            tile[qi + c][j1] = r1[c];
                        }
                    }
                    for (; g < group_size; ++g) {
                        tile[base + g][j] = dot_f32_avx2(q_ptrs[base + g], k0, hdim) * attn_scale;
                        tile[base + g][j1] = dot_f32_avx2(q_ptrs[base + g], k1, hdim) * attn_scale;
                    }
                }
                // Rows this query did not select are excluded from its softmax.
                if ((bits0 & bit) == 0u) {
                    for (u32 g = 0; g < group_size; ++g) tile[base + g][j] = neg_inf;
                }
                if ((bits1 & bit) == 0u) {
                    for (u32 g = 0; g < group_size; ++g) tile[base + g][j1] = neg_inf;
                }
            }
        }

        // Online softmax: turn this tile's logits into weights, rescaling earlier sums.
        for (u32 qi = 0; qi < nq; ++qi) {
            f32* lrow = tile[qi];
            for (u32 j = cnt; j < cnt8; ++j) lrow[j] = neg_inf;
            f32 tmax = row_max[qi];
            for (u32 j = 0; j < cnt; ++j) {
                if (lrow[j] > tmax) tmax = lrow[j];
            }
            if (tmax == neg_inf) {
                std::memset(lrow, 0, static_cast<size_t>(cnt8) * sizeof(f32));
                continue;
            }
            if (row_sum[qi] > 0.0f && tmax > row_max[qi]) {
                const f32 alpha = fast_exp_scalar_qsa(row_max[qi] - tmax);
                row_sum[qi] *= alpha;
                const __m256 va = _mm256_set1_ps(alpha);
                u32 d = 0;
                for (; d + 8u <= hdim; d += 8u) {
                    _mm256_storeu_ps(out_ptrs[qi] + d, _mm256_mul_ps(_mm256_loadu_ps(out_ptrs[qi] + d), va));
                }
                for (; d < hdim; ++d) out_ptrs[qi][d] *= alpha;
            }
            row_max[qi] = tmax;
            const __m256 vtmax = _mm256_set1_ps(tmax);
            const __m256 vneg_inf = _mm256_set1_ps(neg_inf);
            __m256 vsum = _mm256_setzero_ps();
            for (u32 j = 0; j < cnt8; j += 8u) {
                const __m256 logit = _mm256_load_ps(lrow + j);
                const __m256 p = _mm256_and_ps(
                    fast_exp_ps_qsa(_mm256_sub_ps(logit, vtmax)),
                    _mm256_cmp_ps(logit, vneg_inf, _CMP_NEQ_OQ));
                _mm256_store_ps(lrow + j, p);
                vsum = _mm256_add_ps(vsum, p);
            }
            row_sum[qi] += hsum_ps(vsum);
        }

        // Weights past cnt and for unselected rows are already zero, so rows go in fours.
        for (u32 j = 0; j < cnt; j += 4u) {
            const f32* v_rows[4];
            u32 bits = 0u;
            for (u32 r = 0; r < 4u; ++r) {
                const u32 i = i0 + (std::min)(j + r, cnt - 1u);
                v_rows[r] = cache.v_at(positions[i]) + head_off;
                bits |= masks[i];
            }
            for (u32 m = 0; m < n_queries; ++m) {
                if ((bits & (1u << m)) == 0u) continue;
                const u32 base = m * group_size;
                u32 g = 0;
                for (; g + 2u <= group_size; g += 2u) {
                    const u32 qi = base + g;
                    fmadd_2out_4v_avx2(out_ptrs[qi], out_ptrs[qi + 1u], v_rows,
                                       &tile[qi][j], &tile[qi + 1u][j], hdim);
                }
                for (; g < group_size; ++g) {
                    for (u32 r = 0; r < 4u; ++r) {
                        fmadd_vec_f32_avx2(out_ptrs[base + g], v_rows[r], tile[base + g][j + r], hdim);
                    }
                }
            }
        }
    }
}

// GQA over per-token selected positions (sorted ascending) for RAM-resident KV. Requires
// group_size <= 16. Writes gated outputs for all batch_m queries to out_batch.
void run_shared_row_gqa(
    cpu::ThreadPool& pool,
    const KvCacheLayer& cache,
    const QwenSparseAttnParams& params,
    const std::vector<std::vector<u32>>& selected,
    u32 start_pos,
    u32 batch_m,
    const f32* q_and_gate_batch,
    f32* out_batch) {
    const u32 hdim = params.head_dim;
    const u32 group_size = params.num_heads / params.num_kv_heads;
    const u32 q_dim = params.num_heads * hdim;
    const u64 q_gate_stride = static_cast<u64>(q_dim) * 2ULL;
    const f32 attn_scale = 1.0f / std::sqrt(static_cast<f32>(hdim));
    const u32 n_blocks = (batch_m + kQueryBlock - 1u) / kQueryBlock;
    const u32 n_positions = start_pos + batch_m;

    std::vector<std::vector<u32>> block_pos(n_blocks);
    std::vector<std::vector<u8>> block_mask(n_blocks);
    pool.parallel_for(0, n_blocks, [&](u64 b) {
        const u32 m0 = static_cast<u32>(b) * kQueryBlock;
        const u32 mt = (std::min)(kQueryBlock, batch_m - m0);
        std::vector<u8> bits(n_positions, 0u);
        for (u32 m = 0; m < mt; ++m) {
            for (const u32 t : selected[m0 + m]) bits[t] |= static_cast<u8>(1u << m);
        }
        block_pos[b].reserve(n_positions);
        block_mask[b].reserve(n_positions);
        for (u32 t = 0; t < n_positions; ++t) {
            if (bits[t] != 0u) {
                block_pos[b].push_back(t);
                block_mask[b].push_back(bits[t]);
            }
        }
    });

    // With fewer (block, kv head) tasks than workers (decode), split each row range and merge the
    // partial softmax sums, so K/V is still read only once.
    const u32 base_tasks = n_blocks * params.num_kv_heads;
    const u32 splits = (std::max)(1u, (pool.num_threads() + base_tasks - 1u) / base_tasks);
    const u32 nq_max = (std::min)(kQueryBlock, batch_m) * group_size;
    const size_t part_stride = static_cast<size_t>(nq_max) * hdim;

    std::vector<f32> part_out;
    std::vector<f32> part_max;
    std::vector<f32> part_sum;
    if (splits > 1u) {
        const size_t n_tasks = static_cast<size_t>(base_tasks) * splits;
        part_out.resize(n_tasks * part_stride);
        part_max.resize(n_tasks * nq_max);
        part_sum.resize(n_tasks * nq_max);
    }

    pool.parallel_for(0, static_cast<u64>(base_tasks) * splits, [&](u64 task) {
        const u32 base = static_cast<u32>(task / splits);
        const u32 split = static_cast<u32>(task % splits);
        const u32 b = base / params.num_kv_heads;
        const u32 kv_h = base % params.num_kv_heads;
        const u32 m0 = b * kQueryBlock;
        const u32 mt = (std::min)(kQueryBlock, batch_m - m0);
        const u32 n_rows = static_cast<u32>(block_pos[b].size());
        const u32 per_split = (n_rows + splits - 1u) / splits;
        const u32 i_begin = (std::min)(n_rows, split * per_split);
        const u32 i_end = (std::min)(n_rows, i_begin + per_split);

        const f32* q_ptrs[kQueryBlock * 16u];
        f32* out_ptrs[kQueryBlock * 16u];
        f32 row_max[kQueryBlock * 16u];
        f32 row_sum[kQueryBlock * 16u];
        for (u32 m = 0; m < mt; ++m) {
            const f32* qgm = q_and_gate_batch + static_cast<u64>(m0 + m) * q_gate_stride;
            f32* om = out_batch + static_cast<u64>(m0 + m) * q_dim;
            for (u32 g = 0; g < group_size; ++g) {
                const u32 qi = m * group_size + g;
                const u32 h = kv_h * group_size + g;
                q_ptrs[qi] = qgm + static_cast<u64>(h) * 2ULL * hdim;
                out_ptrs[qi] = (splits > 1u)
                    ? part_out.data() + task * part_stride + static_cast<size_t>(qi) * hdim
                    : om + static_cast<u64>(h) * hdim;
            }
        }

        accumulate_shared_rows(cache, hdim, group_size, attn_scale, mt, q_ptrs, out_ptrs,
                               block_pos[b].data(), block_mask[b].data(), i_begin, i_end,
                               static_cast<u64>(kv_h) * hdim, row_max, row_sum);

        for (u32 qi = 0; qi < mt * group_size; ++qi) {
            if (splits > 1u) {
                part_max[task * nq_max + qi] = row_max[qi];
                part_sum[task * nq_max + qi] = row_sum[qi];
            } else {
                const f32 inv = (row_sum[qi] > 0.0f) ? (1.0f / row_sum[qi]) : 0.0f;
                fast_sigmoid_mul_avx2(out_ptrs[qi], q_ptrs[qi] + hdim, inv, hdim);
            }
        }
    });

    if (splits == 1u) {
        return;
    }

    pool.parallel_for(0, static_cast<u64>(batch_m) * params.num_heads, [&](u64 item) {
        const u32 m = static_cast<u32>(item / params.num_heads);
        const u32 h = static_cast<u32>(item % params.num_heads);
        const u32 b = m / kQueryBlock;
        const u32 kv_h = h / group_size;
        const u32 qi = (m % kQueryBlock) * group_size + (h % group_size);
        const u64 task0 = static_cast<u64>(b * params.num_kv_heads + kv_h) * splits;

        f32 gmax = -std::numeric_limits<f32>::infinity();
        for (u32 s = 0; s < splits; ++s) {
            if (part_sum[(task0 + s) * nq_max + qi] > 0.0f) {
                gmax = (std::max)(gmax, part_max[(task0 + s) * nq_max + qi]);
            }
        }
        f32* out = out_batch + static_cast<u64>(m) * q_dim + static_cast<u64>(h) * hdim;
        std::memset(out, 0, static_cast<size_t>(hdim) * sizeof(f32));
        f32 gsum = 0.0f;
        for (u32 s = 0; s < splits; ++s) {
            const f32 ps = part_sum[(task0 + s) * nq_max + qi];
            if (ps <= 0.0f) continue;
            const f32 w = fast_exp_scalar_qsa(part_max[(task0 + s) * nq_max + qi] - gmax);
            gsum += ps * w;
            fmadd_vec_f32_avx2(out, part_out.data() + (task0 + s) * part_stride + static_cast<size_t>(qi) * hdim,
                               w, hdim);
        }
        const f32 inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        const f32* gate = q_and_gate_batch + static_cast<u64>(m) * q_gate_stride +
                          (static_cast<u64>(h) * 2ULL + 1ULL) * hdim;
        fast_sigmoid_mul_avx2(out, gate, inv, hdim);
    });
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
    indexer_stats = {};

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

Status KvCacheLayer::append_batch(const f32* k, const f32* v, const f32* idx_k, u32 count) {
    if (count == 0) {
        return Status::ok();
    }
    if (k == nullptr || v == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "KvCacheLayer::append_batch: null K/V pointer");
    }
    if (static_cast<u64>(seq_len) + static_cast<u64>(count) > static_cast<u64>(max_seq)) {
        return Status::error(StatusCode::BoundsError, "KvCacheLayer::append_batch: KV cache capacity exceeded");
    }

    if (hierarchy != nullptr) {
        Status st = hierarchy->append_batch(kv_layer_index, seq_len, count, k, v);
        if (!st.is_ok()) {
            return st;
        }
    } else {
        const u64 kv_stride = static_cast<u64>(num_kv_heads) * head_dim;
        const size_t copy_bytes = static_cast<size_t>(count) * kv_stride * sizeof(f32);
        std::memcpy(k_at(seq_len), k, copy_bytes);
        std::memcpy(v_at(seq_len), v, copy_bytes);
    }

    if (has_indexer() && idx_k != nullptr) {
        const u64 idx_stride = static_cast<u64>(indexer_kv_heads) * indexer_head_dim;
        const size_t idx_bytes = static_cast<size_t>(count) * idx_stride * sizeof(f32);
        std::memcpy(indexer_k_at(seq_len), idx_k, idx_bytes);
    }

    seq_len += count;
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
        std::nth_element(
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

    // 5. GQA attention grouped by KV head with L1D-resident tiled online softmax + sparse prefetch
    if (cache.hierarchy == nullptr) {
        constexpr u32 kTile = 64u;
        constexpr u32 kMaxGroup = 16u;
        const u32 hdim = params.head_dim;
        for (u32 kv_h = 0; kv_h < params.num_kv_heads; ++kv_h) {
            const u32 h_base = kv_h * group_size;
            const u64 head_off = static_cast<u64>(kv_h) * hdim;
            if (group_size <= kMaxGroup && n_selected > 0u) {
                const f32* q_ptrs[kMaxGroup];
                f32* out_ptrs[kMaxGroup];
                f32 row_max[kMaxGroup];
                f32 row_sum[kMaxGroup];
                f32 tile_logits[kMaxGroup][kTile];
                for (u32 g = 0; g < group_size; ++g) {
                    q_ptrs[g] = q + static_cast<u64>(h_base + g) * hdim;
                    out_ptrs[g] = out + static_cast<u64>(h_base + g) * hdim;
                    row_max[g] = -std::numeric_limits<f32>::infinity();
                    row_sum[g] = 0.0f;
                    std::memset(out_ptrs[g], 0, static_cast<size_t>(hdim) * sizeof(f32));
                }
                for (u32 i0 = 0; i0 < n_selected; i0 += kTile) {
                    const u32 cnt = (std::min)(kTile, n_selected - i0);
                    for (u32 j = 0; j < cnt; ++j) {
                        const u32 idx = i0 + j;
                        if (idx + 2u < n_selected) {
                            _mm_prefetch(reinterpret_cast<const char*>(cache.k_at(selected_positions[idx + 2u]) + head_off), _MM_HINT_T0);
                        }
                        const f32* k_t = cache.k_at(selected_positions[idx]) + head_off;
                        for (u32 g = 0; g < group_size; ++g) {
                            tile_logits[g][j] = dot_f32_avx2(q_ptrs[g], k_t, hdim) * attn_scale;
                        }
                    }
                    for (u32 g = 0; g < group_size; ++g) {
                        f32 tmax = row_max[g];
                        for (u32 j = 0; j < cnt; ++j) {
                            if (tile_logits[g][j] > tmax) tmax = tile_logits[g][j];
                        }
                        if (row_sum[g] > 0.0f) {
                            const f32 alpha = std::exp(row_max[g] - tmax);
                            row_sum[g] *= alpha;
                            const __m256 va = _mm256_set1_ps(alpha);
                            u32 d = 0;
                            for (; d + 8u <= hdim; d += 8u) {
                                _mm256_storeu_ps(out_ptrs[g] + d, _mm256_mul_ps(_mm256_loadu_ps(out_ptrs[g] + d), va));
                            }
                            for (; d < hdim; ++d) out_ptrs[g][d] *= alpha;
                        }
                        row_max[g] = tmax;
                        f32 tsum = 0.0f;
                        for (u32 j = 0; j < cnt; ++j) {
                            const f32 p = std::exp(tile_logits[g][j] - tmax);
                            tile_logits[g][j] = p;
                            tsum += p;
                        }
                        row_sum[g] += tsum;
                    }
                    for (u32 j = 0; j < cnt; ++j) {
                        const u32 idx = i0 + j;
                        if (idx + 2u < n_selected) {
                            _mm_prefetch(reinterpret_cast<const char*>(cache.v_at(selected_positions[idx + 2u]) + head_off), _MM_HINT_T0);
                        }
                        const f32* v_t = cache.v_at(selected_positions[idx]) + head_off;
                        for (u32 g = 0; g < group_size; ++g) {
                            fmadd_vec_f32_avx2(out_ptrs[g], v_t, tile_logits[g][j], hdim);
                        }
                    }
                }
                for (u32 g = 0; g < group_size; ++g) {
                    const f32 inv = (row_sum[g] > 0.0f) ? (1.0f / row_sum[g]) : 0.0f;
                    const __m256 vi = _mm256_set1_ps(inv);
                    u32 d = 0;
                    for (; d + 8u <= hdim; d += 8u) {
                        _mm256_storeu_ps(out_ptrs[g] + d, _mm256_mul_ps(_mm256_loadu_ps(out_ptrs[g] + d), vi));
                    }
                    for (; d < hdim; ++d) out_ptrs[g][d] *= inv;
                }
            } else {
                cache.logits_scratch.resize(n_selected);
                cache.probs_scratch.resize(n_selected);
                f32* logits = cache.logits_scratch.data();
                f32* probs = cache.probs_scratch.data();
                for (u32 g = 0; g < group_size; ++g) {
                    const u32 h = h_base + g;
                    const f32* q_h = q + static_cast<u64>(h) * hdim;
                    for (u32 i = 0; i < n_selected; ++i) {
                        const f32* k_t = cache.k_at(selected_positions[i]) + head_off;
                        logits[i] = dot_f32_avx2(q_h, k_t, hdim) * attn_scale;
                    }
                    cpu::softmax_f32(logits, probs, n_selected);
                    f32* out_h = out + static_cast<u64>(h) * hdim;
                    std::memset(out_h, 0, static_cast<size_t>(hdim) * sizeof(f32));
                    for (u32 i = 0; i < n_selected; ++i) {
                        fmadd_vec_f32_avx2(out_h, cache.v_at(selected_positions[i]) + head_off, probs[i], hdim);
                    }
                }
            }
        }
    } else if (n_selected > 0) {
        cache.logits_scratch.resize(n_selected);
        cache.probs_scratch.resize(n_selected);
        f32* logits = cache.logits_scratch.data();
        f32* probs = cache.probs_scratch.data();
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
            st = cache.hierarchy->get_block_view(cache.kv_layer_index, bidx, bk_ptr, bv_ptr, b_tc, /*pin=*/true);
            if (!st.is_ok()) {
                return st;
            }
            struct BlockPinGuard {
                kv::KvHierarchy* h;
                u32 l;
                u32 b;
                ~BlockPinGuard() { h->unpin_block(l, b); }
            } pin_guard{cache.hierarchy, cache.kv_layer_index, bidx};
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

Status qwen_sparse_attention_batch(
    cpu::ThreadPool& pool,
    KvCacheLayer& cache,
    const QwenSparseAttnParams& params,
    u32 start_pos,
    u32 batch_m,
    f32* q_and_gate_batch,
    f32* k_batch,
    const f32* v_batch,
    const f32* idx_q_batch,
    const f32* idx_k_batch,
    f32* out_batch,
    const IndexerConfig* indexer_cfg,
    cuda::CudaBackend* cuda_backend) {
    if (batch_m == 0) {
        return Status::ok();
    }
    if (q_and_gate_batch == nullptr || k_batch == nullptr || v_batch == nullptr || out_batch == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "qwen_sparse_attention_batch: null pointer");
    }
    if (params.num_heads == 0 || params.num_kv_heads == 0 ||
        (params.num_heads % params.num_kv_heads) != 0 || params.head_dim == 0) {
        return Status::error(StatusCode::InvalidArgument, "qwen_sparse_attention_batch: invalid head configuration");
    }
    if (cache.num_kv_heads != params.num_kv_heads || cache.head_dim != params.head_dim) {
        return Status::error(StatusCode::InvalidArgument, "qwen_sparse_attention_batch: cache dimensions mismatch");
    }

    const u32 q_dim = params.num_heads * params.head_dim;
    const u32 kv_dim = params.num_kv_heads * params.head_dim;
    const u64 q_gate_stride = static_cast<u64>(q_dim) * 2ULL;
    const u64 iq_dim = static_cast<u64>(params.indexer_n_heads) * params.indexer_head_dim;

    // Step 1: Parallelize QK-Norm + partial RoPE across m = 0..batch_m-1
    pool.parallel_for(0, batch_m, [&](u64 m_idx) {
        const u32 m = static_cast<u32>(m_idx);
        f32* qgm = q_and_gate_batch + m_idx * q_gate_stride;
        f32* km = k_batch + m_idx * kv_dim;

        if (params.apply_qk_norm) {
            for (u32 h = 0; h < params.num_heads; ++h) {
                f32* q_h = qgm + static_cast<u64>(h) * 2ULL * params.head_dim;
                cpu::rmsnorm_avx2(q_h, params.q_norm_weight, q_h, params.head_dim, params.rms_norm_eps);
            }
            for (u32 h = 0; h < params.num_kv_heads; ++h) {
                f32* k_h = km + static_cast<u64>(h) * params.head_dim;
                cpu::rmsnorm_avx2(k_h, params.k_norm_weight, k_h, params.head_dim, params.rms_norm_eps);
            }
        }

        if (params.rot_dim > 0) {
            const u64 pos = static_cast<u64>(start_pos) + m;
            apply_rope_partial_strided_f32(
                qgm,
                params.num_heads,
                2ULL * params.head_dim,
                params.head_dim,
                params.rot_dim,
                pos,
                params.rope_theta,
                params.rope_interleaved);
            cpu::rope_partial_f32(
                km,
                params.num_kv_heads,
                params.head_dim,
                params.rot_dim,
                pos,
                params.rope_theta,
                params.rope_interleaved);
        }
    });

    // Step 2: Append all batch_m tokens to cache in one batch
    Status st = cache.append_batch(k_batch, v_batch, idx_k_batch, batch_m);
    if (!st.is_ok()) {
        return st;
    }

    const u32 group_size = params.num_heads / params.num_kv_heads;
    const f32 attn_scale = 1.0f / std::sqrt(static_cast<f32>(params.head_dim));
    const u64 kv_stride = static_cast<u64>(params.num_kv_heads) * params.head_dim;

    if (indexer_cfg != nullptr && indexer_cfg->backend == IndexerBackend::Reference) {
    // Step 3 (Reference): Per-token causal sparse attention + GQA + sigmoid output gate
    for (u32 m = 0; m < batch_m; ++m) {
        const u32 active_seq_len = start_pos + m + 1u;
        const f32* qgm = q_and_gate_batch + static_cast<u64>(m) * q_gate_stride;
        const f32* idx_q = (idx_q_batch != nullptr) ? (idx_q_batch + static_cast<u64>(m) * iq_dim) : nullptr;
        f32* out = out_batch + static_cast<u64>(m) * q_dim;

        // 3a. Determine attended token positions into cache.selected_positions_scratch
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

            auto score_token = [&](u32 t) {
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
            };

            if (active_seq_len >= 256 && pool.num_threads() > 1) {
                pool.parallel_for(0, active_seq_len, [&](u64 t_idx) {
                    score_token(static_cast<u32>(t_idx));
                });
            } else {
                for (u32 t = 0; t < active_seq_len; ++t) {
                    score_token(t);
                }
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
        if (n_selected == 0) {
            std::memset(out, 0, static_cast<size_t>(q_dim) * sizeof(f32));
            continue;
        }

        const bool use_parallel_heads = (n_selected >= 128 && pool.num_threads() > 1);
        const size_t scratch_elems = use_parallel_heads
            ? static_cast<size_t>(params.num_heads) * n_selected
            : static_cast<size_t>(n_selected);
        cache.logits_scratch.resize(scratch_elems);
        cache.probs_scratch.resize(scratch_elems);

        // 3b. Materialize K/V pointers when hierarchy != nullptr (1 get_block_view per unique block)
        const f32* k_gathered = nullptr;
        const f32* v_gathered = nullptr;
        if (cache.hierarchy != nullptr) {
            const u32 block_size = cache.hierarchy->block_size_tokens();
            if (block_size == 0) {
                return Status::error(StatusCode::InvalidArgument,
                                     "qwen_sparse_attention_batch: invalid KvHierarchy block_size_tokens");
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

            cache.k_gather_scratch.resize(static_cast<size_t>(n_selected) * kv_stride);
            cache.v_gather_scratch.resize(static_cast<size_t>(n_selected) * kv_stride);
            f32* k_dst = cache.k_gather_scratch.data();
            f32* v_dst = cache.v_gather_scratch.data();

            u32 i = 0;
            while (i < n_selected) {
                const u32 bidx = selected_positions[i] / block_size;
                const f32* bk_ptr = nullptr;
                const f32* bv_ptr = nullptr;
                u32 b_tc = 0;
                st = cache.hierarchy->get_block_view(cache.kv_layer_index, bidx, bk_ptr, bv_ptr, b_tc, /*pin=*/true);
                if (!st.is_ok()) {
                    return st;
                }
                struct BlockPinGuard {
                    kv::KvHierarchy* h;
                    u32 l;
                    u32 b;
                    ~BlockPinGuard() { h->unpin_block(l, b); }
                } pin_guard{cache.hierarchy, cache.kv_layer_index, bidx};
                while (i < n_selected && (selected_positions[i] / block_size) == bidx) {
                    const u32 offset = selected_positions[i] % block_size;
                    if (offset >= b_tc || bk_ptr == nullptr || bv_ptr == nullptr) {
                        return Status::error(StatusCode::BoundsError,
                                             "qwen_sparse_attention_batch: token offset out of block bounds");
                    }
                    std::memcpy(
                        k_dst + static_cast<u64>(i) * kv_stride,
                        bk_ptr + static_cast<u64>(offset) * kv_stride,
                        kv_stride * sizeof(f32));
                    std::memcpy(
                        v_dst + static_cast<u64>(i) * kv_stride,
                        bv_ptr + static_cast<u64>(offset) * kv_stride,
                        kv_stride * sizeof(f32));
                    ++i;
                }
            }
            k_gathered = k_dst;
            v_gathered = v_dst;
        }

        // 3c. GQA attention + softmax + AVX2 weighted V sum + sigmoid output gate
        auto run_head = [&](u32 h) {
            const u32 kv_h = h / group_size;
            const f32* q_h = qgm + static_cast<u64>(h) * 2ULL * params.head_dim;
            const f32* gate_h = qgm + (static_cast<u64>(h) * 2ULL + 1ULL) * params.head_dim;
            const u64 buf_off = use_parallel_heads ? (static_cast<u64>(h) * n_selected) : 0ULL;
            f32* logits = cache.logits_scratch.data() + buf_off;
            f32* probs = cache.probs_scratch.data() + buf_off;

            if (cache.hierarchy == nullptr) {
                const u64 head_off = static_cast<u64>(kv_h) * params.head_dim;
                for (u32 i = 0; i < n_selected; ++i) {
                    const u32 t = selected_positions[i];
                    const f32* k_t = cache.k_at(t) + head_off;
                    logits[i] = dot_f32_avx2(q_h, k_t, params.head_dim) * attn_scale;
                }

                cpu::softmax_f32(logits, probs, n_selected);

                f32* out_h = out + static_cast<u64>(h) * params.head_dim;
                std::memset(out_h, 0, static_cast<u64>(params.head_dim) * sizeof(f32));

                for (u32 i = 0; i < n_selected; ++i) {
                    const u32 t = selected_positions[i];
                    const f32* v_t = cache.v_at(t) + head_off;
                    fmadd_vec_f32_avx2(out_h, v_t, probs[i], params.head_dim);
                }

                for (u32 d = 0; d < params.head_dim; ++d) {
                    out_h[d] *= sigmoid_scalar(gate_h[d]);
                }
            } else {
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

                for (u32 d = 0; d < params.head_dim; ++d) {
                    out_h[d] *= sigmoid_scalar(gate_h[d]);
                }
            }
        };

        if (use_parallel_heads) {
            pool.parallel_for(0, params.num_heads, [&](u64 h_idx) {
                run_head(static_cast<u32>(h_idx));
            });
        } else {
            for (u32 h = 0; h < params.num_heads; ++h) {
                run_head(h);
            }
        }
    }

    return Status::ok();
    }  // end Reference backend

    // Fast path: Avx2 / Cuda / Auto
    const IndexerConfig cfg = (indexer_cfg != nullptr) ? *indexer_cfg : IndexerConfig{};
    const bool stats_on = cfg.stats_enabled;
    const u32 max_active_seq_len = start_pos + batch_m;
    const bool can_use_indexer =
        cache.has_indexer() && idx_q_batch != nullptr &&
        params.indexer_n_heads > 0 && params.indexer_kv_heads > 0 &&
        (params.indexer_n_heads % params.indexer_kv_heads) == 0;
    const bool need_indexer_for_batch =
        (params.indexer_budget > 0 && max_active_seq_len > params.indexer_budget && can_use_indexer);

    using Clock = std::chrono::steady_clock;
    const auto elapsed_ms = [](Clock::time_point t0, Clock::time_point t1) -> f64 {
        return std::chrono::duration<f64, std::milli>(t1 - t0).count();
    };

    // Stage 1: 4x-Reduced Indexer Scoring
    if (need_indexer_for_batch) {
        const auto t_score_0 = stats_on ? Clock::now() : Clock::time_point{};
        cache.idx_scores_scratch.resize(static_cast<size_t>(batch_m) * max_active_seq_len);

        if (params.indexer_kv_heads == 1) {
            const u32 idx_head_dim = params.indexer_head_dim;
            const f32 idx_scale = 1.0f / std::sqrt(static_cast<f32>(idx_head_dim));
            cache.idx_q_sum_scratch.resize(static_cast<size_t>(batch_m) * idx_head_dim);

            for (u32 m = 0; m < batch_m; ++m) {
                const f32* iq_m = idx_q_batch + static_cast<u64>(m) * iq_dim;
                f32* q_sum_m = cache.idx_q_sum_scratch.data() + static_cast<u64>(m) * idx_head_dim;
                std::memcpy(q_sum_m, iq_m, static_cast<size_t>(idx_head_dim) * sizeof(f32));
                for (u32 ih = 1; ih < params.indexer_n_heads; ++ih) {
                    const f32* iq_h = iq_m + static_cast<u64>(ih) * idx_head_dim;
                    for (u32 d = 0; d < idx_head_dim; ++d) {
                        q_sum_m[d] += iq_h[d];
                    }
                }
                for (u32 d = 0; d < idx_head_dim; ++d) {
                    q_sum_m[d] *= idx_scale;
                }
            }

            const bool try_cuda = (cfg.backend == IndexerBackend::Cuda &&
                                   cuda_backend != nullptr && cuda_backend->is_available());

            bool used_cuda = false;
            if (try_cuda) {
                const Status cst = cuda_backend->indexer_score_sync(
                    cache.idx_q_sum_scratch.data(),
                    cache.indexer_k_cache.data(),
                    cache.idx_scores_scratch.data(),
                    batch_m,
                    max_active_seq_len,
                    idx_head_dim,
                    cfg.gpu_budget_mb);
                if (cst.is_ok()) {
                    used_cuda = true;
                    if (stats_on) {
                        ++cache.indexer_stats.cuda_calls;
                    }
                }
            }

            if (!used_cuda) {
                if (stats_on) {
                    ++cache.indexer_stats.avx2_calls;
                }
                const u32 tile_size = (cfg.tile_size > 0u) ? cfg.tile_size : 64u;
                const u32 num_t_tiles = (max_active_seq_len + tile_size - 1u) / tile_size;
                pool.parallel_for(0, num_t_tiles, [&](u64 tile_idx) {
                    const u32 t_begin = static_cast<u32>(tile_idx) * tile_size;
                    const u32 t_end = (std::min)(max_active_seq_len, t_begin + tile_size);
                    for (u32 t = t_begin; t < t_end; ++t) {
                        const f32* ik_t = cache.indexer_k_at(t);
                        u32 m = (t > start_pos) ? (t - start_pos) : 0u;
                        for (; m + 4u <= batch_m; m += 4u) {
                            const f32* q4 = cache.idx_q_sum_scratch.data() + static_cast<u64>(m) * idx_head_dim;
                            const u64 row = static_cast<u64>(m) * max_active_seq_len + t;
                            dot_4q_k_avx2(q4, q4 + idx_head_dim, q4 + 2u * idx_head_dim, q4 + 3u * idx_head_dim,
                                          ik_t, idx_head_dim, 1.0f,
                                          cache.idx_scores_scratch[row],
                                          cache.idx_scores_scratch[row + max_active_seq_len],
                                          cache.idx_scores_scratch[row + 2ULL * max_active_seq_len],
                                          cache.idx_scores_scratch[row + 3ULL * max_active_seq_len]);
                        }
                        for (; m < batch_m; ++m) {
                            const f32* q_sum_m =
                                cache.idx_q_sum_scratch.data() + static_cast<u64>(m) * idx_head_dim;
                            cache.idx_scores_scratch[static_cast<u64>(m) * max_active_seq_len + t] =
                                dot_f32_avx2(q_sum_m, ik_t, idx_head_dim);
                        }
                    }
                });
            }
        } else {
            if (stats_on) {
                ++cache.indexer_stats.avx2_calls;
            }
            const u32 idx_group = params.indexer_n_heads / params.indexer_kv_heads;
            const f32 idx_scale = 1.0f / std::sqrt(static_cast<f32>(params.indexer_head_dim));
            pool.parallel_for(0, max_active_seq_len, [&](u64 t_idx) {
                const u32 t = static_cast<u32>(t_idx);
                const f32* ik_t = cache.indexer_k_at(t);
                const u32 m_start = (t > start_pos) ? (t - start_pos) : 0u;
                for (u32 m = m_start; m < batch_m; ++m) {
                    const f32* idx_q = idx_q_batch + static_cast<u64>(m) * iq_dim;
                    f32 total_score = 0.0f;
                    for (u32 ih = 0; ih < params.indexer_n_heads; ++ih) {
                        const u32 ikv = ih / idx_group;
                        const f32* iq_h = idx_q + static_cast<u64>(ih) * params.indexer_head_dim;
                        const f32* ik_h = ik_t + static_cast<u64>(ikv) * params.indexer_head_dim;
                        total_score += dot_f32_avx2(iq_h, ik_h, params.indexer_head_dim) * idx_scale;
                    }
                    cache.idx_scores_scratch[static_cast<u64>(m) * max_active_seq_len + t] = total_score;
                }
            });
        }

        if (stats_on) {
            const auto t_score_1 = Clock::now();
            cache.indexer_stats.score_ms += elapsed_ms(t_score_0, t_score_1);
            for (u32 m = 0; m < batch_m; ++m) {
                const u32 active_seq_len = start_pos + m + 1u;
                if (active_seq_len > params.indexer_budget) {
                    cache.indexer_stats.total_scored_pairs += active_seq_len;
                }
            }
        }
    }

    // Stage 2: Parallel Exact Top-K
    const auto t_topk_0 = stats_on ? Clock::now() : Clock::time_point{};
    std::vector<std::vector<u32>> batch_selected(batch_m);
    pool.parallel_for_range(0, batch_m, [&](u64 m_begin, u64 m_end) {
        for (u64 m_idx = m_begin; m_idx < m_end; ++m_idx) {
            const u32 m = static_cast<u32>(m_idx);
            const u32 active_seq_len = start_pos + m + 1u;
            auto& selected = batch_selected[m];

            if (params.indexer_budget == 0 || active_seq_len <= params.indexer_budget) {
                selected.resize(active_seq_len);
                for (u32 t = 0; t < active_seq_len; ++t) {
                    selected[t] = t;
                }
            } else if (can_use_indexer) {
                select_top_positions(
                    cache.idx_scores_scratch.data() + static_cast<u64>(m) * max_active_seq_len,
                    active_seq_len, params.indexer_budget, selected);
            } else {
                const u32 start = active_seq_len - params.indexer_budget;
                selected.resize(params.indexer_budget);
                for (u32 i = 0; i < params.indexer_budget; ++i) {
                    selected[i] = start + i;
                }
            }
        }
    });
    if (stats_on) {
        cache.indexer_stats.topk_ms += elapsed_ms(t_topk_0, Clock::now());
    }

    // Stage 3: Parallel KV-Head-Shared GQA
    const auto t_gqa_0 = stats_on ? Clock::now() : Clock::time_point{};
    u32 hier_block_size = 0;
    std::vector<u32> bidx_to_slot;
    std::vector<u32> slot_tokens;
    u64 hier_block_elems = 0;
    if (cache.hierarchy != nullptr) {
        hier_block_size = cache.hierarchy->block_size_tokens();
        if (hier_block_size == 0) {
            return Status::error(StatusCode::InvalidArgument,
                                 "qwen_sparse_attention_batch: invalid KvHierarchy block_size_tokens");
        }
        hier_block_elems = static_cast<u64>(hier_block_size) * kv_stride;
        auto& unique_blocks = cache.block_prefetch_scratch;
        unique_blocks.clear();
        u32 max_bidx = 0;
        for (u32 m = 0; m < batch_m; ++m) {
            for (const u32 t : batch_selected[m]) {
                const u32 bidx = t / hier_block_size;
                unique_blocks.push_back(bidx);
                if (bidx > max_bidx) {
                    max_bidx = bidx;
                }
            }
        }
        if (!unique_blocks.empty()) {
            std::sort(unique_blocks.begin(), unique_blocks.end());
            unique_blocks.erase(std::unique(unique_blocks.begin(), unique_blocks.end()),
                                unique_blocks.end());
            st = cache.hierarchy->prefetch_blocks(cache.kv_layer_index, unique_blocks);
            if (!st.is_ok()) {
                return st;
            }
            bidx_to_slot.assign(static_cast<size_t>(max_bidx) + 1u,
                                (std::numeric_limits<u32>::max)());
            slot_tokens.resize(unique_blocks.size(), 0u);
            cache.k_gather_scratch.resize(static_cast<size_t>(unique_blocks.size()) *
                                          hier_block_elems);
            cache.v_gather_scratch.resize(static_cast<size_t>(unique_blocks.size()) *
                                          hier_block_elems);
            for (u32 slot = 0; slot < static_cast<u32>(unique_blocks.size()); ++slot) {
                const u32 bidx = unique_blocks[slot];
                bidx_to_slot[bidx] = slot;
                const f32* bk_ptr = nullptr;
                const f32* bv_ptr = nullptr;
                u32 b_tc = 0;
                st = cache.hierarchy->get_block_view(
                    cache.kv_layer_index, bidx, bk_ptr, bv_ptr, b_tc, /*pin=*/true);
                if (!st.is_ok()) {
                    return st;
                }
                struct BlockPinGuard {
                    kv::KvHierarchy* h;
                    u32 l;
                    u32 b;
                    ~BlockPinGuard() { h->unpin_block(l, b); }
                } pin_guard{cache.hierarchy, cache.kv_layer_index, bidx};
                if (b_tc > hier_block_size || bk_ptr == nullptr || bv_ptr == nullptr) {
                    return Status::error(StatusCode::BoundsError,
                                         "qwen_sparse_attention_batch: invalid block view");
                }
                slot_tokens[slot] = b_tc;
                const size_t copy_bytes =
                    static_cast<size_t>(b_tc) * kv_stride * sizeof(f32);
                std::memcpy(cache.k_gather_scratch.data() + static_cast<u64>(slot) * hier_block_elems,
                            bk_ptr,
                            copy_bytes);
                std::memcpy(cache.v_gather_scratch.data() + static_cast<u64>(slot) * hier_block_elems,
                            bv_ptr,
                            copy_bytes);
            }
        }
    }

    // Fast contiguous multi-M attention shares each K/V tile across 4 or 8 query tokens,
    // choosing 8 only when enough tasks remain to occupy the worker pool. Long-context
    // decode uses split-KV across physical cores with AVX2 online softmax.
    if (cache.hierarchy == nullptr && !need_indexer_for_batch && group_size <= 16u &&
        params.num_kv_heads > 0u && batch_m >= 1u) {
        const u32 tasks_at_group_eight =
            ((batch_m + 7u) / 8u) * params.num_kv_heads;
        const u32 kGroupM = tasks_at_group_eight >= pool.num_threads() ? 8u : 4u;
        constexpr u32 kTile = 64u;
        const u32 hdim = params.head_dim;
        const u32 m_chunks = (batch_m + kGroupM - 1u) / kGroupM;
        const u32 max_t_all = start_pos + batch_m;

        // Flash-Decoding split-KV when batch_m <= 4 and seq_len is large (exact 1x K/V read across 6 cores).
        if (batch_m <= 4u && max_t_all >= 256u && m_chunks == 1u) {
            constexpr u32 kSplits = 3u;
            const u32 nq = batch_m * group_size;
            const u64 total_tasks = static_cast<u64>(params.num_kv_heads) * kSplits;
            const u32 tiles_total = (max_t_all + kTile - 1u) / kTile;
            const u32 tiles_per_split = (tiles_total + kSplits - 1u) / kSplits;
            const size_t part_stride_out = static_cast<size_t>(nq) * hdim;
            thread_local std::vector<f32> part_out;
            thread_local std::vector<f32> part_max;
            thread_local std::vector<f32> part_sum;
            const size_t need_out = static_cast<size_t>(total_tasks) * part_stride_out;
            const size_t need_ms = static_cast<size_t>(total_tasks) * nq;
            if (part_out.size() < need_out) part_out.resize(need_out);
            if (part_max.size() < need_ms) part_max.resize(need_ms);
            if (part_sum.size() < need_ms) part_sum.resize(need_ms);
            f32* const p_out_base = part_out.data();
            f32* const p_max_base = part_max.data();
            f32* const p_sum_base = part_sum.data();
            std::fill_n(p_out_base, need_out, 0.0f);
            std::fill_n(p_max_base, need_ms, -std::numeric_limits<f32>::infinity());
            std::fill_n(p_sum_base, need_ms, 0.0f);

            pool.parallel_for(0, total_tasks, [&](u64 task_idx) {
                const u32 kv_h = static_cast<u32>(task_idx / kSplits);
                const u32 sp = static_cast<u32>(task_idx % kSplits);
                const u32 t_start = sp * tiles_per_split * kTile;
                const u32 t_end = (std::min)(max_t_all, (sp + 1u) * tiles_per_split * kTile);
                if (t_start >= t_end) return;

                constexpr u32 kMaxQ = 4u * 16u;
                const f32* q_ptrs[kMaxQ];
                f32* out_ptrs[kMaxQ];
                u32 q_max_t[kMaxQ];
                f32 row_max[kMaxQ];
                f32 row_sum[kMaxQ];
                alignas(32) f32 tile_logits[kMaxQ][kTile];

                const u32 h_base = kv_h * group_size;
                const u64 head_off = static_cast<u64>(kv_h) * hdim;
                f32* po_base = p_out_base + task_idx * part_stride_out;
                f32* pm_base = p_max_base + task_idx * nq;
                f32* ps_base = p_sum_base + task_idx * nq;

                for (u32 m = 0; m < batch_m; ++m) {
                    const f32* qgm = q_and_gate_batch + static_cast<u64>(m) * q_gate_stride;
                    for (u32 lg = 0; lg < group_size; ++lg) {
                        const u32 qi = m * group_size + lg;
                        q_ptrs[qi] = qgm + static_cast<u64>(h_base + lg) * 2ULL * hdim;
                        out_ptrs[qi] = po_base + static_cast<size_t>(qi) * hdim;
                        q_max_t[qi] = start_pos + m;
                        row_max[qi] = -std::numeric_limits<f32>::infinity();
                        row_sum[qi] = 0.0f;
                    }
                }

                for (u32 t0 = t_start; t0 < t_end; t0 += kTile) {
                    const u32 cnt = (std::min)(kTile, t_end - t0);
                    const bool full_causal = (t0 + cnt - 1u <= start_pos);
                    if (full_causal) {
                        for (u32 j = 0; j < cnt; ++j) {
                            const u32 t = t0 + j;
                            if (t + 2u < t_end) {
                                _mm_prefetch(reinterpret_cast<const char*>(cache.k_at(t + 2u) + head_off), _MM_HINT_T0);
                            }
                            const f32* k_t = cache.k_at(t) + head_off;
                            u32 qi = 0;
                            for (; qi + 3u < nq; qi += 4u) {
                                dot_4q_k_avx2(q_ptrs[qi], q_ptrs[qi + 1u], q_ptrs[qi + 2u], q_ptrs[qi + 3u],
                                              k_t, hdim, attn_scale,
                                              tile_logits[qi][j], tile_logits[qi + 1u][j],
                                              tile_logits[qi + 2u][j], tile_logits[qi + 3u][j]);
                            }
                            for (; qi < nq; ++qi) {
                                tile_logits[qi][j] = dot_f32_avx2(q_ptrs[qi], k_t, hdim) * attn_scale;
                            }
                        }
                    } else {
                        for (u32 j = 0; j < cnt; ++j) {
                            const u32 t = t0 + j;
                            if (t + 2u < t_end) {
                                _mm_prefetch(reinterpret_cast<const char*>(cache.k_at(t + 2u) + head_off), _MM_HINT_T0);
                            }
                            const f32* k_t = cache.k_at(t) + head_off;
                            for (u32 qi = 0; qi < nq; ++qi) {
                                tile_logits[qi][j] = (t <= q_max_t[qi])
                                    ? (dot_f32_avx2(q_ptrs[qi], k_t, hdim) * attn_scale)
                                    : -std::numeric_limits<f32>::infinity();
                            }
                        }
                    }

                    for (u32 qi = 0; qi < nq; ++qi) {
                        f32* lrow = tile_logits[qi];
                        f32 tmax = row_max[qi];
                        for (u32 j = 0; j < cnt; ++j) {
                            if (lrow[j] > tmax) tmax = lrow[j];
                        }
                        if (!std::isfinite(tmax)) continue;
                        if (row_sum[qi] > 0.0f) {
                            const f32 alpha = fast_exp_scalar_qsa(row_max[qi] - tmax);
                            row_sum[qi] *= alpha;
                            const __m256 va = _mm256_set1_ps(alpha);
                            u32 d = 0;
                            for (; d + 8u <= hdim; d += 8u) {
                                _mm256_storeu_ps(out_ptrs[qi] + d, _mm256_mul_ps(_mm256_loadu_ps(out_ptrs[qi] + d), va));
                            }
                            for (; d < hdim; ++d) out_ptrs[qi][d] *= alpha;
                        }
                        row_max[qi] = tmax;
                        const __m256 vtmax = _mm256_set1_ps(tmax);
                        __m256 vsum = _mm256_setzero_ps();
                        u32 j = 0;
                        for (; j + 8u <= cnt; j += 8u) {
                            const __m256 p = fast_exp_ps_qsa(_mm256_sub_ps(_mm256_loadu_ps(lrow + j), vtmax));
                            _mm256_storeu_ps(lrow + j, p);
                            vsum = _mm256_add_ps(vsum, p);
                        }
                        f32 tsum = hsum_ps(vsum);
                        for (; j < cnt; ++j) {
                            const f32 p = (full_causal || t0 + j <= q_max_t[qi])
                                ? fast_exp_scalar_qsa(lrow[j] - tmax)
                                : 0.0f;
                            lrow[j] = p;
                            tsum += p;
                        }
                        row_sum[qi] += tsum;
                    }

                    if (full_causal) {
                        for (u32 j = 0; j < cnt; ++j) {
                            const u32 t = t0 + j;
                            if (t + 2u < t_end) {
                                _mm_prefetch(reinterpret_cast<const char*>(cache.v_at(t + 2u) + head_off), _MM_HINT_T0);
                            }
                            const f32* v_t = cache.v_at(t) + head_off;
                            u32 qi = 0;
                            for (; qi + 3u < nq; qi += 4u) {
                                fmadd_4out_v_avx2(out_ptrs[qi], out_ptrs[qi + 1u], out_ptrs[qi + 2u], out_ptrs[qi + 3u],
                                                  v_t, tile_logits[qi][j], tile_logits[qi + 1u][j],
                                                  tile_logits[qi + 2u][j], tile_logits[qi + 3u][j], hdim);
                            }
                            for (; qi < nq; ++qi) {
                                fmadd_vec_f32_avx2(out_ptrs[qi], v_t, tile_logits[qi][j], hdim);
                            }
                        }
                    } else {
                        for (u32 j = 0; j < cnt; ++j) {
                            const u32 t = t0 + j;
                            if (t + 2u < t_end) {
                                _mm_prefetch(reinterpret_cast<const char*>(cache.v_at(t + 2u) + head_off), _MM_HINT_T0);
                            }
                            const f32* v_t = cache.v_at(t) + head_off;
                            for (u32 qi = 0; qi < nq; ++qi) {
                                if (t <= q_max_t[qi]) {
                                    fmadd_vec_f32_avx2(out_ptrs[qi], v_t, tile_logits[qi][j], hdim);
                                }
                            }
                        }
                    }
                }
                for (u32 qi = 0; qi < nq; ++qi) {
                    pm_base[qi] = row_max[qi];
                    ps_base[qi] = row_sum[qi];
                }
            });

            // Exact online-softmax merge across splits
            for (u32 kv_h = 0; kv_h < params.num_kv_heads; ++kv_h) {
                const u32 h_base = kv_h * group_size;
                for (u32 m = 0; m < batch_m; ++m) {
                    const f32* qgm = q_and_gate_batch + static_cast<u64>(m) * q_gate_stride;
                    f32* om = out_batch + static_cast<u64>(m) * q_dim;
                    for (u32 lg = 0; lg < group_size; ++lg) {
                        const u32 qi = m * group_size + lg;
                        f32 gmax = -std::numeric_limits<f32>::infinity();
                        for (u32 sp = 0; sp < kSplits; ++sp) {
                            const u64 tidx = static_cast<u64>(kv_h) * kSplits + sp;
                            if (part_sum[tidx * nq + qi] > 0.0f && part_max[tidx * nq + qi] > gmax) {
                                gmax = part_max[tidx * nq + qi];
                            }
                        }
                        f32* out_g = om + static_cast<u64>(h_base + lg) * hdim;
                        std::memset(out_g, 0, static_cast<size_t>(hdim) * sizeof(f32));
                        f32 gsum = 0.0f;
                        for (u32 sp = 0; sp < kSplits; ++sp) {
                            const u64 tidx = static_cast<u64>(kv_h) * kSplits + sp;
                            const f32 ps = part_sum[tidx * nq + qi];
                            if (ps <= 0.0f) continue;
                            const f32 w = fast_exp_scalar_qsa(part_max[tidx * nq + qi] - gmax);
                            gsum += ps * w;
                            fmadd_vec_f32_avx2(out_g, part_out.data() + tidx * part_stride_out + static_cast<size_t>(qi) * hdim, w, hdim);
                        }
                        const f32 inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
                        const f32* gate_g = qgm + (static_cast<u64>(h_base + lg) * 2ULL + 1ULL) * hdim;
                        fast_sigmoid_mul_avx2(out_g, gate_g, inv, hdim);
                    }
                }
            }
            if (stats_on) {
                cache.indexer_stats.gqa_ms += elapsed_ms(t_gqa_0, Clock::now());
            }
            return Status::ok();
        }

        const u32 sub_g = group_size;
        const u32 g_chunks = (group_size + sub_g - 1u) / sub_g;
        const u64 total_tasks = static_cast<u64>(m_chunks) * params.num_kv_heads * g_chunks;

        pool.parallel_for_range(0, total_tasks, [&](u64 task_begin, u64 task_end) {
            constexpr u32 kMaxQ = 8u * 16u;
            const f32* q_ptrs[kMaxQ];
            f32* out_ptrs[kMaxQ];
            u32 q_max_t[kMaxQ];
            f32 row_max[kMaxQ];
            f32 row_sum[kMaxQ];
            alignas(32) f32 tile_logits[kMaxQ][kTile];

            for (u64 task_idx = task_begin; task_idx < task_end; ++task_idx) {
                const u32 gc = static_cast<u32>(task_idx % g_chunks);
                const u64 rem = task_idx / g_chunks;
                const u32 kv_h = static_cast<u32>(rem % params.num_kv_heads);
                const u32 mc = static_cast<u32>(rem / params.num_kv_heads);
                const u32 m0 = mc * kGroupM;
                const u32 mt = (std::min)(kGroupM, batch_m - m0);
                const u32 g0 = gc * sub_g;
                const u32 gn = (std::min)(sub_g, group_size - g0);
                const u32 nq = mt * gn;
                const u32 h_base = kv_h * group_size + g0;
                const u64 head_off = static_cast<u64>(kv_h) * hdim;
                const u32 max_t = start_pos + m0 + mt;

                for (u32 lm = 0; lm < mt; ++lm) {
                    const u32 m = m0 + lm;
                    const f32* qgm = q_and_gate_batch + static_cast<u64>(m) * q_gate_stride;
                    f32* om = out_batch + static_cast<u64>(m) * q_dim;
                    for (u32 lg = 0; lg < gn; ++lg) {
                        const u32 qi = lm * gn + lg;
                        q_ptrs[qi] = qgm + static_cast<u64>(h_base + lg) * 2ULL * hdim;
                        out_ptrs[qi] = om + static_cast<u64>(h_base + lg) * hdim;
                        q_max_t[qi] = start_pos + m;
                        row_max[qi] = -std::numeric_limits<f32>::infinity();
                        row_sum[qi] = 0.0f;
                        std::memset(out_ptrs[qi], 0, static_cast<size_t>(hdim) * sizeof(f32));
                    }
                }

                for (u32 t0 = 0; t0 < max_t; t0 += kTile) {
                    const u32 cnt = (std::min)(kTile, max_t - t0);
                    const bool full_causal = (t0 + cnt - 1u <= start_pos + m0);

                    if (full_causal) {
                        for (u32 j = 0; j < cnt; ++j) {
                            const u32 t = t0 + j;
                            if (t + 2u < max_t) {
                                _mm_prefetch(reinterpret_cast<const char*>(cache.k_at(t + 2u) + head_off), _MM_HINT_T0);
                            }
                            const f32* k_t = cache.k_at(t) + head_off;
                            u32 qi = 0;
                            for (; qi + 3u < nq; qi += 4u) {
                                dot_4q_k_avx2(q_ptrs[qi], q_ptrs[qi + 1u], q_ptrs[qi + 2u], q_ptrs[qi + 3u],
                                              k_t, hdim, attn_scale,
                                              tile_logits[qi][j], tile_logits[qi + 1u][j],
                                              tile_logits[qi + 2u][j], tile_logits[qi + 3u][j]);
                            }
                            for (; qi < nq; ++qi) {
                                tile_logits[qi][j] = dot_f32_avx2(q_ptrs[qi], k_t, hdim) * attn_scale;
                            }
                        }
                    } else {
                        for (u32 j = 0; j < cnt; ++j) {
                            const u32 t = t0 + j;
                            if (t + 2u < max_t) {
                                _mm_prefetch(reinterpret_cast<const char*>(cache.k_at(t + 2u) + head_off), _MM_HINT_T0);
                            }
                            const f32* k_t = cache.k_at(t) + head_off;
                            for (u32 qi = 0; qi < nq; ++qi) {
                                tile_logits[qi][j] = (t <= q_max_t[qi])
                                    ? (dot_f32_avx2(q_ptrs[qi], k_t, hdim) * attn_scale)
                                    : -std::numeric_limits<f32>::infinity();
                            }
                        }
                    }

                    for (u32 qi = 0; qi < nq; ++qi) {
                        f32* lrow = tile_logits[qi];
                        f32 tmax = row_max[qi];
                        for (u32 j = 0; j < cnt; ++j) {
                            if (lrow[j] > tmax) tmax = lrow[j];
                        }
                        if (row_sum[qi] > 0.0f) {
                            const f32 alpha = fast_exp_scalar_qsa(row_max[qi] - tmax);
                            row_sum[qi] *= alpha;
                            const __m256 va = _mm256_set1_ps(alpha);
                            u32 d = 0;
                            for (; d + 8u <= hdim; d += 8u) {
                                _mm256_storeu_ps(out_ptrs[qi] + d, _mm256_mul_ps(_mm256_loadu_ps(out_ptrs[qi] + d), va));
                            }
                            for (; d < hdim; ++d) out_ptrs[qi][d] *= alpha;
                        }
                        row_max[qi] = tmax;
                        const __m256 vtmax = _mm256_set1_ps(tmax);
                        __m256 vsum = _mm256_setzero_ps();
                        u32 j = 0;
                        for (; j + 8u <= cnt; j += 8u) {
                            const __m256 p = fast_exp_ps_qsa(_mm256_sub_ps(_mm256_loadu_ps(lrow + j), vtmax));
                            _mm256_storeu_ps(lrow + j, p);
                            vsum = _mm256_add_ps(vsum, p);
                        }
                        f32 tsum = hsum_ps(vsum);
                        for (; j < cnt; ++j) {
                            const f32 p = (full_causal || t0 + j <= q_max_t[qi])
                                ? fast_exp_scalar_qsa(lrow[j] - tmax)
                                : 0.0f;
                            lrow[j] = p;
                            tsum += p;
                        }
                        row_sum[qi] += tsum;
                    }

                    if (full_causal) {
                        for (u32 j = 0; j < cnt; ++j) {
                            const u32 t = t0 + j;
                            if (t + 2u < max_t) {
                                _mm_prefetch(reinterpret_cast<const char*>(cache.v_at(t + 2u) + head_off), _MM_HINT_T0);
                            }
                            const f32* v_t = cache.v_at(t) + head_off;
                            u32 qi = 0;
                            for (; qi + 3u < nq; qi += 4u) {
                                fmadd_4out_v_avx2(out_ptrs[qi], out_ptrs[qi + 1u], out_ptrs[qi + 2u], out_ptrs[qi + 3u],
                                                  v_t, tile_logits[qi][j], tile_logits[qi + 1u][j],
                                                  tile_logits[qi + 2u][j], tile_logits[qi + 3u][j], hdim);
                            }
                            for (; qi < nq; ++qi) {
                                fmadd_vec_f32_avx2(out_ptrs[qi], v_t, tile_logits[qi][j], hdim);
                            }
                        }
                    } else {
                        for (u32 j = 0; j < cnt; ++j) {
                            const u32 t = t0 + j;
                            if (t + 2u < max_t) {
                                _mm_prefetch(reinterpret_cast<const char*>(cache.v_at(t + 2u) + head_off), _MM_HINT_T0);
                            }
                            const f32* v_t = cache.v_at(t) + head_off;
                            for (u32 qi = 0; qi < nq; ++qi) {
                                if (t <= q_max_t[qi]) {
                                    fmadd_vec_f32_avx2(out_ptrs[qi], v_t, tile_logits[qi][j], hdim);
                                }
                            }
                        }
                    }
                }

                for (u32 lm = 0; lm < mt; ++lm) {
                    const u32 m = m0 + lm;
                    const f32* qgm = q_and_gate_batch + static_cast<u64>(m) * q_gate_stride;
                    for (u32 lg = 0; lg < gn; ++lg) {
                        const u32 qi = lm * gn + lg;
                        const f32 inv = (row_sum[qi] > 0.0f) ? (1.0f / row_sum[qi]) : 0.0f;
                        const f32* gate_g = qgm + (static_cast<u64>(h_base + lg) * 2ULL + 1ULL) * hdim;
                        fast_sigmoid_mul_avx2(out_ptrs[qi], gate_g, inv, hdim);
                    }
                }
            }
        });
        if (stats_on) {
            cache.indexer_stats.gqa_ms += elapsed_ms(t_gqa_0, Clock::now());
        }
        return Status::ok();
    }

    // Shared-row sparse GQA for RAM-resident KV. Neighbouring query tokens select mostly the same
    // K/V positions, so a block of queries walks the union of their selections once and each query
    // skips the rows it did not select. Matches per-token attention up to float summation order and
    // cuts K/V memory traffic by up to kQueryBlock.
    if (cache.hierarchy == nullptr && group_size <= 16u) {
        run_shared_row_gqa(pool, cache, params, batch_selected, start_pos, batch_m,
                           q_and_gate_batch, out_batch);
        if (stats_on) {
            cache.indexer_stats.gqa_ms += elapsed_ms(t_gqa_0, Clock::now());
        }
        return Status::ok();
    }

    const u64 total_gqa_tasks = static_cast<u64>(batch_m) * params.num_kv_heads;
    std::atomic<bool> has_gqa_err{false};
    Status gqa_err = Status::ok();
    std::mutex gqa_err_mutex;

    pool.parallel_for_range(0, total_gqa_tasks, [&](u64 task_begin, u64 task_end) {
        std::vector<f32> logits_buf;
        std::vector<f32> probs_buf;

        for (u64 task_idx = task_begin; task_idx < task_end; ++task_idx) {
            if (has_gqa_err.load(std::memory_order_relaxed)) {
                return;
            }

            const u32 m = static_cast<u32>(task_idx / params.num_kv_heads);
            const u32 kv_h = static_cast<u32>(task_idx % params.num_kv_heads);
            const auto& selected = batch_selected[m];
            const u32 n_selected = static_cast<u32>(selected.size());
            const f32* qgm = q_and_gate_batch + static_cast<u64>(m) * q_gate_stride;
            f32* out = out_batch + static_cast<u64>(m) * q_dim;
            const u32 h_base = kv_h * group_size;

            if (n_selected == 0) {
                for (u32 g = 0; g < group_size; ++g) {
                    std::memset(out + static_cast<u64>(h_base + g) * params.head_dim,
                                0,
                                static_cast<size_t>(params.head_dim) * sizeof(f32));
                }
                continue;
            }

            logits_buf.resize(static_cast<size_t>(group_size) * n_selected);
            probs_buf.resize(static_cast<size_t>(group_size) * n_selected);
            const u64 head_off = static_cast<u64>(kv_h) * params.head_dim;

            if (cache.hierarchy == nullptr) {
                // group_size > 16; smaller groups use run_shared_row_gqa above.
                const u32 hdim = params.head_dim;
                for (u32 i = 0; i < n_selected; ++i) {
                    const f32* k_t = cache.k_at(selected[i]) + head_off;
                    for (u32 g = 0; g < group_size; ++g) {
                        const f32* q_g = qgm + static_cast<u64>(h_base + g) * 2ULL * hdim;
                        logits_buf[static_cast<size_t>(g) * n_selected + i] =
                            dot_f32_avx2(q_g, k_t, hdim) * attn_scale;
                    }
                }
                for (u32 g = 0; g < group_size; ++g) {
                    cpu::softmax_f32(&logits_buf[static_cast<size_t>(g) * n_selected],
                                     &probs_buf[static_cast<size_t>(g) * n_selected],
                                     n_selected);
                    std::memset(out + static_cast<u64>(h_base + g) * hdim,
                                0,
                                static_cast<size_t>(hdim) * sizeof(f32));
                }
                for (u32 i = 0; i < n_selected; ++i) {
                    const f32* v_t = cache.v_at(selected[i]) + head_off;
                    for (u32 g = 0; g < group_size; ++g) {
                        f32* out_g = out + static_cast<u64>(h_base + g) * hdim;
                        fmadd_vec_f32_avx2(out_g,
                                           v_t,
                                           probs_buf[static_cast<size_t>(g) * n_selected + i],
                                           hdim);
                    }
                }
            } else {
                const f32* k_base = cache.k_gather_scratch.data();
                const f32* v_base = cache.v_gather_scratch.data();
                for (u32 i = 0; i < n_selected; ++i) {
                    const u32 t = selected[i];
                    const u32 bidx = t / hier_block_size;
                    const u32 offset = t % hier_block_size;
                    const u32 slot = bidx_to_slot[bidx];
                    if (slot == (std::numeric_limits<u32>::max)() || offset >= slot_tokens[slot]) {
                        std::lock_guard<std::mutex> lock(gqa_err_mutex);
                        if (!has_gqa_err.load(std::memory_order_relaxed)) {
                            gqa_err = Status::error(
                                StatusCode::BoundsError,
                                "qwen_sparse_attention_batch: token offset out of block bounds");
                            has_gqa_err.store(true, std::memory_order_release);
                        }
                        return;
                    }
                    const f32* k_t = k_base + static_cast<u64>(slot) * hier_block_elems +
                                     static_cast<u64>(offset) * kv_stride + head_off;
                    for (u32 g = 0; g < group_size; ++g) {
                        const f32* q_g =
                            qgm + static_cast<u64>(h_base + g) * 2ULL * params.head_dim;
                        logits_buf[static_cast<size_t>(g) * n_selected + i] =
                            dot_f32_avx2(q_g, k_t, params.head_dim) * attn_scale;
                    }
                }

                for (u32 g = 0; g < group_size; ++g) {
                    cpu::softmax_f32(&logits_buf[static_cast<size_t>(g) * n_selected],
                                     &probs_buf[static_cast<size_t>(g) * n_selected],
                                     n_selected);
                    std::memset(out + static_cast<u64>(h_base + g) * params.head_dim,
                                0,
                                static_cast<size_t>(params.head_dim) * sizeof(f32));
                }

                for (u32 i = 0; i < n_selected; ++i) {
                    const u32 t = selected[i];
                    const u32 slot = bidx_to_slot[t / hier_block_size];
                    const u32 offset = t % hier_block_size;
                    const f32* v_t = v_base + static_cast<u64>(slot) * hier_block_elems +
                                     static_cast<u64>(offset) * kv_stride + head_off;
                    for (u32 g = 0; g < group_size; ++g) {
                        f32* out_g = out + static_cast<u64>(h_base + g) * params.head_dim;
                        fmadd_vec_f32_avx2(out_g,
                                           v_t,
                                           probs_buf[static_cast<size_t>(g) * n_selected + i],
                                           params.head_dim);
                    }
                }
            }

            for (u32 g = 0; g < group_size; ++g) {
                const f32* gate_g =
                    qgm + (static_cast<u64>(h_base + g) * 2ULL + 1ULL) * params.head_dim;
                f32* out_g = out + static_cast<u64>(h_base + g) * params.head_dim;
                for (u32 d = 0; d < params.head_dim; ++d) {
                    out_g[d] *= sigmoid_scalar(gate_g[d]);
                }
            }
        }
    });

    if (has_gqa_err.load(std::memory_order_acquire)) {
        return gqa_err;
    }

    if (stats_on) {
        cache.indexer_stats.gqa_ms += elapsed_ms(t_gqa_0, Clock::now());
    }

    return Status::ok();
}

}  // namespace wininfer::attention
