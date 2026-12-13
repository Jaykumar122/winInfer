// Owner: Agent C (CPU TurboCore)

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/quant_types.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace wininfer::cpu {

namespace {

inline f32 hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

inline f32 hmax_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(2, 3, 0, 1)));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtss_f32(m);
}

inline i32 hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_hadd_epi32(sum, sum);
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(sum);
}

inline f32 f16_to_f32_avx(u16 h) noexcept {
    const __m128i v = _mm_cvtsi32_si128(static_cast<i32>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

inline __m256 fast_exp_ps(__m256 x) noexcept {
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

inline f32 dot_f32_avx2(const f32* a, const f32* b, u64 n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    u64 i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));

    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }

    f32 sum = hsum_ps(acc0);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline f32 vec_dot_f16_f32_avx2(const void* vx, const f32* y, u64 n) noexcept {
    const auto* x = static_cast<const u16*>(vx);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    u64 i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 0));
        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 8));
        const __m256 f0 = _mm256_cvtph_ps(h0);
        const __m256 f1 = _mm256_cvtph_ps(h1);
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(y + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(y + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);

    for (; i + 8 <= n; i += 8) {
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m256 f0 = _mm256_cvtph_ps(h0);
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(y + i), acc0);
    }

    f32 sum = hsum_ps(acc0);
    for (; i < n; ++i) {
        sum += f16_to_f32_avx(x[i]) * y[i];
    }
    return sum;
}

inline f32 vec_dot_bf16_f32_avx2(const void* vx, const f32* y, u64 n) noexcept {
    const auto* x = static_cast<const u16*>(vx);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    u64 i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 0));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 8));
        const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(y + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(y + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);

    for (; i + 8 <= n; i += 8) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(y + i), acc0);
    }

    f32 sum = hsum_ps(acc0);
    for (; i < n; ++i) {
        sum += bf16_to_fp32(x[i]) * y[i];
    }
    return sum;
}

inline void fma_u8x16_ps(
    __m128i bytes16,
    const f32* y,
    __m256& qy_acc,
    __m256& sy_acc) noexcept {
    const __m256 y0 = _mm256_loadu_ps(y + 0);
    const __m256 y1 = _mm256_loadu_ps(y + 8);
    const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes16));
    const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes16, 8)));

    qy_acc = _mm256_fmadd_ps(q0, y0, qy_acc);
    qy_acc = _mm256_fmadd_ps(q1, y1, qy_acc);
    sy_acc = _mm256_add_ps(sy_acc, _mm256_add_ps(y0, y1));
}

inline __m256 dot_i8x16_ps(__m128i bytes16, const f32* y) noexcept {
    const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes16));
    const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(bytes16, 8)));
    __m256 acc = _mm256_mul_ps(q0, _mm256_loadu_ps(y + 0));
    acc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(y + 8), acc);
    return acc;
}

inline void unpack_q4_k_scales(const u8* scales, i32 sc[8], i32 m[8]) noexcept {
    for (u32 j = 0; j < 4; ++j) {
        sc[j] = static_cast<i32>(scales[j] & 63u);
        m[j]  = static_cast<i32>(scales[j + 4] & 63u);
    }
    for (u32 j = 4; j < 8; ++j) {
        sc[j] = static_cast<i32>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m[j]  = static_cast<i32>((scales[j + 4] >> 4)    | ((scales[j]     >> 6) << 4));
    }
}

inline void dot_f32_4rows_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* x,
    u64 n,
    f32* out4) noexcept {
    const auto* r0 = reinterpret_cast<const f32*>(w_base + 0 * row_bytes);
    const auto* r1 = reinterpret_cast<const f32*>(w_base + 1 * row_bytes);
    const auto* r2 = reinterpret_cast<const f32*>(w_base + 2 * row_bytes);
    const auto* r3 = reinterpret_cast<const f32*>(w_base + 3 * row_bytes);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps();
    __m256 b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps();
    __m256 b3 = _mm256_setzero_ps();

    u64 i = 0;
    for (; i + 16 <= n; i += 16) {
        if (i + 64 < n) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + i + 64), _MM_HINT_T0);
        }
        const __m256 x0 = _mm256_loadu_ps(x + i + 0);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8);

        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 0), x0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + 8), x1, b0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 0), x0, a1);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + 8), x1, b1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i + 0), x0, a2);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i + 8), x1, b2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i + 0), x0, a3);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i + 8), x1, b3);
    }

    a0 = _mm256_add_ps(a0, b0);
    a1 = _mm256_add_ps(a1, b1);
    a2 = _mm256_add_ps(a2, b2);
    a3 = _mm256_add_ps(a3, b3);

    for (; i + 8 <= n; i += 8) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), x0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), x0, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), x0, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), x0, a3);
    }

    f32 s0 = hsum_ps(a0);
    f32 s1 = hsum_ps(a1);
    f32 s2 = hsum_ps(a2);
    f32 s3 = hsum_ps(a3);
    for (; i < n; ++i) {
        const f32 xv = x[i];
        s0 += r0[i] * xv;
        s1 += r1[i] * xv;
        s2 += r2[i] * xv;
        s3 += r3[i] * xv;
    }

    out4[0] = s0;
    out4[1] = s1;
    out4[2] = s2;
    out4[3] = s3;
}

inline void vec_dot_bf16_f32_4rows_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* y,
    u64 n,
    f32* out4) noexcept {
    const auto* r0 = reinterpret_cast<const u16*>(w_base + 0 * row_bytes);
    const auto* r1 = reinterpret_cast<const u16*>(w_base + 1 * row_bytes);
    const auto* r2 = reinterpret_cast<const u16*>(w_base + 2 * row_bytes);
    const auto* r3 = reinterpret_cast<const u16*>(w_base + 3 * row_bytes);

    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps();
    __m256 b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps();
    __m256 b3 = _mm256_setzero_ps();

    u64 i = 0;
    for (; i + 16 <= n; i += 16) {
        if (i + 64 < n) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + i + 64), _MM_HINT_T0);
        }
        const __m256 y0 = _mm256_loadu_ps(y + i + 0);
        const __m256 y1 = _mm256_loadu_ps(y + i + 8);

        const __m256 f00 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i + 0))), 16));
        const __m256 f01 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i + 8))), 16));
        a0 = _mm256_fmadd_ps(f00, y0, a0);
        b0 = _mm256_fmadd_ps(f01, y1, b0);

        const __m256 f10 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i + 0))), 16));
        const __m256 f11 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i + 8))), 16));
        a1 = _mm256_fmadd_ps(f10, y0, a1);
        b1 = _mm256_fmadd_ps(f11, y1, b1);

        const __m256 f20 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + i + 0))), 16));
        const __m256 f21 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + i + 8))), 16));
        a2 = _mm256_fmadd_ps(f20, y0, a2);
        b2 = _mm256_fmadd_ps(f21, y1, b2);

        const __m256 f30 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + i + 0))), 16));
        const __m256 f31 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + i + 8))), 16));
        a3 = _mm256_fmadd_ps(f30, y0, a3);
        b3 = _mm256_fmadd_ps(f31, y1, b3);
    }

    a0 = _mm256_add_ps(a0, b0);
    a1 = _mm256_add_ps(a1, b1);
    a2 = _mm256_add_ps(a2, b2);
    a3 = _mm256_add_ps(a3, b3);

    for (; i + 8 <= n; i += 8) {
        const __m256 y0 = _mm256_loadu_ps(y + i);
        const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + i))), 16));
        const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + i))), 16));
        const __m256 f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2 + i))), 16));
        const __m256 f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3 + i))), 16));
        a0 = _mm256_fmadd_ps(f0, y0, a0);
        a1 = _mm256_fmadd_ps(f1, y0, a1);
        a2 = _mm256_fmadd_ps(f2, y0, a2);
        a3 = _mm256_fmadd_ps(f3, y0, a3);
    }

    f32 s0 = hsum_ps(a0);
    f32 s1 = hsum_ps(a1);
    f32 s2 = hsum_ps(a2);
    f32 s3 = hsum_ps(a3);
    for (; i < n; ++i) {
        const f32 yv = y[i];
        s0 += bf16_to_fp32(r0[i]) * yv;
        s1 += bf16_to_fp32(r1[i]) * yv;
        s2 += bf16_to_fp32(r2[i]) * yv;
        s3 += bf16_to_fp32(r3[i]) * yv;
    }

    out4[0] = s0;
    out4[1] = s1;
    out4[2] = s2;
    out4[3] = s3;
}

inline void vec_dot_q8_0_f32_4rows_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* y,
    u64 n,
    f32* out4) noexcept {
    const auto* r0 = reinterpret_cast<const BlockQ8_0*>(w_base + 0 * row_bytes);
    const auto* r1 = reinterpret_cast<const BlockQ8_0*>(w_base + 1 * row_bytes);
    const auto* r2 = reinterpret_cast<const BlockQ8_0*>(w_base + 2 * row_bytes);
    const auto* r3 = reinterpret_cast<const BlockQ8_0*>(w_base + 3 * row_bytes);
    const u64 nb = n / kQK8_0;

    __m256 total0 = _mm256_setzero_ps();
    __m256 total1 = _mm256_setzero_ps();
    __m256 total2 = _mm256_setzero_ps();
    __m256 total3 = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 2), _MM_HINT_T0);
        }
        const f32* yb = y + b * kQK8_0;
        const __m256 y0 = _mm256_loadu_ps(yb + 0);
        const __m256 y1 = _mm256_loadu_ps(yb + 8);
        const __m256 y2 = _mm256_loadu_ps(yb + 16);
        const __m256 y3 = _mm256_loadu_ps(yb + 24);

        const BlockQ8_0* blks[4] = {&r0[b], &r1[b], &r2[b], &r3[b]};
        __m256* totals[4] = {&total0, &total1, &total2, &total3};

        for (u32 k = 0; k < 4; ++k) {
            const __m256 vd = _mm256_set1_ps(f16_to_f32_avx(blks[k]->d));
            const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[k]->qs + 0));
            const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[k]->qs + 16));

            __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo)), y0);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8))), y1, acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi)), y2, acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8))), y3, acc);

            *totals[k] = _mm256_fmadd_ps(vd, acc, *totals[k]);
        }
    }

    out4[0] = hsum_ps(total0);
    out4[1] = hsum_ps(total1);
    out4[2] = hsum_ps(total2);
    out4[3] = hsum_ps(total3);
}

inline void vec_dot_q4_0_f32_4rows_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* y,
    u64 n,
    f32* out4) noexcept {
    const auto* r0 = reinterpret_cast<const BlockQ4_0*>(w_base + 0 * row_bytes);
    const auto* r1 = reinterpret_cast<const BlockQ4_0*>(w_base + 1 * row_bytes);
    const auto* r2 = reinterpret_cast<const BlockQ4_0*>(w_base + 2 * row_bytes);
    const auto* r3 = reinterpret_cast<const BlockQ4_0*>(w_base + 3 * row_bytes);
    const u64 nb = n / kQK4_0;

    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);

    __m256 total0 = _mm256_setzero_ps();
    __m256 total1 = _mm256_setzero_ps();
    __m256 total2 = _mm256_setzero_ps();
    __m256 total3 = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 2), _MM_HINT_T0);
        }
        const f32* yb = y + b * kQK4_0;
        const __m256 y0 = _mm256_loadu_ps(yb + 0);
        const __m256 y1 = _mm256_loadu_ps(yb + 8);
        const __m256 y2 = _mm256_loadu_ps(yb + 16);
        const __m256 y3 = _mm256_loadu_ps(yb + 24);

        const BlockQ4_0* blks[4] = {&r0[b], &r1[b], &r2[b], &r3[b]};
        __m256* totals[4] = {&total0, &total1, &total2, &total3};

        for (u32 k = 0; k < 4; ++k) {
            const __m256 vd = _mm256_set1_ps(f16_to_f32_avx(blks[k]->d));
            const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[k]->qs));
            const __m128i q_lo = _mm_sub_epi8(_mm_and_si128(qs, mask_lo), bias8);
            const __m128i q_hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo), bias8);

            __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo)), y0);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8))), y1, acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi)), y2, acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8))), y3, acc);

            *totals[k] = _mm256_fmadd_ps(vd, acc, *totals[k]);
        }
    }

    out4[0] = hsum_ps(total0);
    out4[1] = hsum_ps(total1);
    out4[2] = hsum_ps(total2);
    out4[3] = hsum_ps(total3);
}

inline void dot_f32_m_tokens_avx2(
    const f32* w_row,
    const f32* X_tile,
    u64 cols,
    u64 mt,
    f32* out_m,
    u64 out_stride) noexcept {
    __m256 acc[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };

    u64 i = 0;
    for (; i + 8 <= cols; i += 8) {
        const __m256 vw = _mm256_loadu_ps(w_row + i);
        for (u64 t = 0; t < mt; ++t) {
            acc[t] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(X_tile + t * cols + i), acc[t]);
        }
    }

    f32 sums[4]{};
    for (u64 t = 0; t < mt; ++t) {
        sums[t] = hsum_ps(acc[t]);
    }
    for (; i < cols; ++i) {
        const f32 wv = w_row[i];
        for (u64 t = 0; t < mt; ++t) {
            sums[t] += wv * X_tile[t * cols + i];
        }
    }
    for (u64 t = 0; t < mt; ++t) {
        out_m[t * out_stride] = sums[t];
    }
}

inline void vec_dot_bf16_m_tokens_avx2(
    const u16* w_row,
    const f32* X_tile,
    u64 cols,
    u64 mt,
    f32* out_m,
    u64 out_stride) noexcept {
    __m256 acc[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };

    u64 i = 0;
    for (; i + 8 <= cols; i += 8) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + i));
        const __m256 vw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
        for (u64 t = 0; t < mt; ++t) {
            acc[t] = _mm256_fmadd_ps(vw, _mm256_loadu_ps(X_tile + t * cols + i), acc[t]);
        }
    }

    f32 sums[4]{};
    for (u64 t = 0; t < mt; ++t) {
        sums[t] = hsum_ps(acc[t]);
    }
    for (; i < cols; ++i) {
        const f32 wv = bf16_to_fp32(w_row[i]);
        for (u64 t = 0; t < mt; ++t) {
            sums[t] += wv * X_tile[t * cols + i];
        }
    }
    for (u64 t = 0; t < mt; ++t) {
        out_m[t * out_stride] = sums[t];
    }
}

inline void vec_dot_q8_0_m_tokens_avx2(
    const BlockQ8_0* w_blocks,
    const f32* X_tile,
    u64 cols,
    u64 mt,
    f32* out_m,
    u64 out_stride) noexcept {
    const u64 nb = cols / kQK8_0;
    __m256 totals[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };

    for (u64 b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_blocks + b + 2), _MM_HINT_T0);
        }
        const BlockQ8_0& blk = w_blocks[b];
        const __m256 vd = _mm256_set1_ps(f16_to_f32_avx(blk.d));
        const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 0));
        const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16));
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));

        const u64 off = b * kQK8_0;
        for (u64 t = 0; t < mt; ++t) {
            const f32* xb = X_tile + t * cols + off;
            __m256 acc = _mm256_mul_ps(f0, _mm256_loadu_ps(xb + 0));
            acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), acc);
            acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), acc);
            acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), acc);
            totals[t] = _mm256_fmadd_ps(vd, acc, totals[t]);
        }
    }

    for (u64 t = 0; t < mt; ++t) {
        out_m[t * out_stride] = hsum_ps(totals[t]);
    }
}

inline void vec_dot_q4_0_m_tokens_avx2(
    const BlockQ4_0* w_blocks,
    const f32* X_tile,
    u64 cols,
    u64 mt,
    f32* out_m,
    u64 out_stride) noexcept {
    const u64 nb = cols / kQK4_0;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);

    __m256 totals[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };

    for (u64 b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_blocks + b + 2), _MM_HINT_T0);
        }
        const BlockQ4_0& blk = w_blocks[b];
        const __m256 vd = _mm256_set1_ps(f16_to_f32_avx(blk.d));
        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
        const __m128i q_lo = _mm_sub_epi8(_mm_and_si128(qs, mask_lo), bias8);
        const __m128i q_hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo), bias8);
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));

        const u64 off = b * kQK4_0;
        for (u64 t = 0; t < mt; ++t) {
            const f32* xb = X_tile + t * cols + off;
            __m256 acc = _mm256_mul_ps(f0, _mm256_loadu_ps(xb + 0));
            acc = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), acc);
            acc = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), acc);
            acc = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), acc);
            totals[t] = _mm256_fmadd_ps(vd, acc, totals[t]);
        }
    }

    for (u64 t = 0; t < mt; ++t) {
        out_m[t * out_stride] = hsum_ps(totals[t]);
    }
}

inline void vec_dot_q4_k_q8_k_m_tokens_avx2(
    const BlockQ4_K* w_blocks,
    const u8* q8k_tile,
    u64 q8k_row_bytes,
    u64 cols,
    u64 mt,
    f32* out_m,
    u64 out_stride) noexcept {
    const u64 nb = cols / kQK_K;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    f32 sums[4]{};

    for (u64 b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_blocks + b + 2), _MM_HINT_T0);
        }
        const BlockQ4_K& xb = w_blocks[b];
        i32 sc[8]{};
        i32 m[8]{};
        unpack_q4_k_scales(xb.scales, sc, m);
        const __m256i m_vec = _mm256_setr_epi32(
            m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]);

        __m256i acc[4] = {
            _mm256_setzero_si256(), _mm256_setzero_si256(),
            _mm256_setzero_si256(), _mm256_setzero_si256()
        };
        const QuantizedQ8KBlock* ybs[4]{};
        for (u64 t = 0; t < mt; ++t) {
            ybs[t] = reinterpret_cast<const QuantizedQ8KBlock*>(q8k_tile + t * q8k_row_bytes) + b;
        }

        for (u32 j = 0; j < 4; ++j) {
            const __m256i qbits = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xb.qs + j * 32));
            const __m256i q_lo = _mm256_and_si256(qbits, mask_lo);
            const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(qbits, 4), mask_lo);
            const u32 is = j * 2;
            const __m256i vsc0 = _mm256_set1_epi32(sc[is]);
            const __m256i vsc1 = _mm256_set1_epi32(sc[is + 1]);

            for (u64 t = 0; t < mt; ++t) {
                const __m256i y_lo = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(ybs[t]->qs + j * 64 + 0));
                const __m256i y_hi = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(ybs[t]->qs + j * 64 + 32));
                const __m256i s_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, y_lo), ones16);
                const __m256i s_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, y_hi), ones16);
                acc[t] = _mm256_add_epi32(acc[t], _mm256_mullo_epi32(s_lo, vsc0));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_mullo_epi32(s_hi, vsc1));
            }
        }

        const f32 d_w = f16_to_f32_avx(xb.d);
        const f32 dmin_w = f16_to_f32_avx(xb.dmin);
        for (u64 t = 0; t < mt; ++t) {
            const __m256i bsums16 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(ybs[t]->bsums));
            const i32 min_sum = hsum_epi32(
                _mm256_mullo_epi32(_mm256_madd_epi16(bsums16, ones16), m_vec));
            sums[t] += ybs[t]->d * (d_w * static_cast<f32>(hsum_epi32(acc[t]))
                                  - dmin_w * static_cast<f32>(min_sum));
        }
    }

    for (u64 t = 0; t < mt; ++t) {
        out_m[t * out_stride] = sums[t];
    }
}

inline void vec_dot_q4_k_q8_k_4rows_avx2(
    const u8* w_base,
    u64 row_bytes,
    const void* vy_q8k,
    u64 n,
    f32* out4) noexcept {
    const auto* r0 = reinterpret_cast<const BlockQ4_K*>(w_base + 0 * row_bytes);
    const auto* r1 = reinterpret_cast<const BlockQ4_K*>(w_base + 1 * row_bytes);
    const auto* r2 = reinterpret_cast<const BlockQ4_K*>(w_base + 2 * row_bytes);
    const auto* r3 = reinterpret_cast<const BlockQ4_K*>(w_base + 3 * row_bytes);
    const auto* y_blocks = static_cast<const QuantizedQ8KBlock*>(vy_q8k);
    const u64 nb = n / kQK_K;

    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    f32 sum0 = 0.0f;
    f32 sum1 = 0.0f;
    f32 sum2 = 0.0f;
    f32 sum3 = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 2), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 2), _MM_HINT_T0);
        }

        const QuantizedQ8KBlock& yb = y_blocks[b];
        const f32 d_y = yb.d;
        const __m256i bsums16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.bsums));
        const __m256i bsum_pairs32 = _mm256_madd_epi16(bsums16, ones16);

        const BlockQ4_K* blks[4] = {&r0[b], &r1[b], &r2[b], &r3[b]};
        i32 sc[4][8]{};
        i32 m[4][8]{};
        i32 min_sum[4]{};
        __m256i acc[4];

        for (u32 k = 0; k < 4; ++k) {
            unpack_q4_k_scales(blks[k]->scales, sc[k], m[k]);
            const __m256i m_vec = _mm256_setr_epi32(
                m[k][0], m[k][1], m[k][2], m[k][3],
                m[k][4], m[k][5], m[k][6], m[k][7]);
            min_sum[k] = hsum_epi32(_mm256_mullo_epi32(bsum_pairs32, m_vec));
            acc[k] = _mm256_setzero_si256();
        }

        for (u32 j = 0; j < 4; ++j) {
            const __m256i y_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + j * 64 + 0));
            const __m256i y_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + j * 64 + 32));
            const u32 is = j * 2;

            for (u32 k = 0; k < 4; ++k) {
                const __m256i qbits = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(blks[k]->qs + j * 32));
                const __m256i q_lo = _mm256_and_si256(qbits, mask_lo);
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(qbits, 4), mask_lo);

                const __m256i s_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, y_lo), ones16);
                const __m256i s_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, y_hi), ones16);

                acc[k] = _mm256_add_epi32(
                    acc[k], _mm256_mullo_epi32(s_lo, _mm256_set1_epi32(sc[k][is])));
                acc[k] = _mm256_add_epi32(
                    acc[k], _mm256_mullo_epi32(s_hi, _mm256_set1_epi32(sc[k][is + 1])));
            }
        }

        sum0 += d_y * (f16_to_f32_avx(blks[0]->d) * static_cast<f32>(hsum_epi32(acc[0]))
                     - f16_to_f32_avx(blks[0]->dmin) * static_cast<f32>(min_sum[0]));
        sum1 += d_y * (f16_to_f32_avx(blks[1]->d) * static_cast<f32>(hsum_epi32(acc[1]))
                     - f16_to_f32_avx(blks[1]->dmin) * static_cast<f32>(min_sum[1]));
        sum2 += d_y * (f16_to_f32_avx(blks[2]->d) * static_cast<f32>(hsum_epi32(acc[2]))
                     - f16_to_f32_avx(blks[2]->dmin) * static_cast<f32>(min_sum[2]));
        sum3 += d_y * (f16_to_f32_avx(blks[3]->d) * static_cast<f32>(hsum_epi32(acc[3]))
                     - f16_to_f32_avx(blks[3]->dmin) * static_cast<f32>(min_sum[3]));
    }

    out4[0] = sum0;
    out4[1] = sum1;
    out4[2] = sum2;
    out4[3] = sum3;
}

}  // namespace

void quantize_row_q8_k_avx2(const f32* x, void* vx_q8k, u64 n) {
    auto* blocks = static_cast<QuantizedQ8KBlock*>(vx_q8k);
    const u64 nb = n / kQK_K;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    for (u64 b = 0; b < nb; ++b) {
        const f32* xb = x + b * kQK_K;
        QuantizedQ8KBlock& blk = blocks[b];

        __m256 max0 = _mm256_setzero_ps();
        __m256 max1 = _mm256_setzero_ps();
        __m256 max2 = _mm256_setzero_ps();
        __m256 max3 = _mm256_setzero_ps();

        for (u64 j = 0; j < kQK_K; j += 32) {
            max0 = _mm256_max_ps(max0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j +  0)));
            max1 = _mm256_max_ps(max1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j +  8)));
            max2 = _mm256_max_ps(max2, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j + 16)));
            max3 = _mm256_max_ps(max3, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + j + 24)));
        }
        const __m256 max_v = _mm256_max_ps(_mm256_max_ps(max0, max1), _mm256_max_ps(max2, max3));
        const f32 amax = hmax_ps(max_v);

        const f32 d = amax / 127.0f;
        const f32 id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        blk.d = d;
        const __m256 vid = _mm256_set1_ps(id);

        for (u64 j = 0; j < kQK_K; j += 32) {
            const __m256i v0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j +  0), vid));
            const __m256i v1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j +  8), vid));
            const __m256i v2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 16), vid));
            const __m256i v3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 24), vid));

            const __m256i p16_01 = _mm256_packs_epi32(v0, v1);
            const __m256i p16_23 = _mm256_packs_epi32(v2, v3);
            const __m256i p8_raw = _mm256_packs_epi16(p16_01, p16_23);
            const __m256i q8 = _mm256_permutevar8x32_epi32(p8_raw, perm);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk.qs + j), q8);

            const __m256i pairs = _mm256_maddubs_epi16(ones_u8, q8);
            const __m256i quads = _mm256_madd_epi16(pairs, ones_i16);
            const __m256i s0 = _mm256_hadd_epi32(quads, quads);
            const __m256i s1 = _mm256_hadd_epi32(s0, s0);
            blk.bsums[j / 16 + 0] = static_cast<i16>(_mm256_extract_epi32(s1, 0));
            blk.bsums[j / 16 + 1] = static_cast<i16>(_mm256_extract_epi32(s1, 4));
        }
    }
}

f32 vec_dot_q4_k_q8_k_avx2(const void* vx_q4k, const void* vy_q8k, u64 n) {
    const auto* x_blocks = static_cast<const BlockQ4_K*>(vx_q4k);
    const auto* y_blocks = static_cast<const QuantizedQ8KBlock*>(vy_q8k);
    const u64 nb = n / kQK_K;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    f32 total = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(x_blocks + b + 1), _MM_HINT_T0);
        }

        const BlockQ4_K& xb = x_blocks[b];
        const QuantizedQ8KBlock& yb = y_blocks[b];

        i32 sc[8]{};
        i32 m[8]{};
        unpack_q4_k_scales(xb.scales, sc, m);

        const __m256i bsums16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.bsums));
        const __m256i bsum_pairs32 = _mm256_madd_epi16(bsums16, ones16);
        const __m256i m_vec = _mm256_setr_epi32(
            m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]);
        const i32 min_sum = hsum_epi32(_mm256_mullo_epi32(bsum_pairs32, m_vec));

        __m256i acc = _mm256_setzero_si256();
        for (u32 j = 0; j < 4; ++j) {
            const __m256i qbits = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(xb.qs + j * 32));
            const __m256i q_lo = _mm256_and_si256(qbits, mask_lo);
            const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(qbits, 4), mask_lo);

            const __m256i y_lo = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(yb.qs + j * 64 + 0));
            const __m256i y_hi = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(yb.qs + j * 64 + 32));

            const __m256i s_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, y_lo), ones16);
            const __m256i s_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, y_hi), ones16);

            const u32 is = j * 2;
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(s_lo, _mm256_set1_epi32(sc[is])));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(s_hi, _mm256_set1_epi32(sc[is + 1])));
        }

        const f32 d_w = f16_to_f32_avx(xb.d);
        const f32 dmin_w = f16_to_f32_avx(xb.dmin);
        const f32 d_y = yb.d;
        total += (d_w * d_y) * static_cast<f32>(hsum_epi32(acc))
               - (dmin_w * d_y) * static_cast<f32>(min_sum);
    }

    return total;
}

void rmsnorm_avx2(const f32* x, const f32* weight, f32* y, u64 n, f32 eps) {
    if (n == 0) {
        return;
    }

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    u64 i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 v0 = _mm256_loadu_ps(x + i + 0);
        const __m256 v1 = _mm256_loadu_ps(x + i + 8);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        acc1 = _mm256_fmadd_ps(v1, v1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(v0, v0, acc0);
    }
    f32 sum_sq = hsum_ps(acc0);
    for (; i < n; ++i) {
        sum_sq += x[i] * x[i];
    }

    const f32 inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<f32>(n) + eps);
    const __m256 v_inv = _mm256_set1_ps(inv_rms);

    i = 0;
    if (weight != nullptr) {
        for (; i + 8 <= n; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            const __m256 vw = _mm256_loadu_ps(weight + i);
            const __m256 res = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw);
            _mm256_storeu_ps(y + i, res);
        }
        for (; i < n; ++i) {
            y[i] = x[i] * inv_rms * weight[i];
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(y + i, _mm256_mul_ps(vx, v_inv));
        }
        for (; i < n; ++i) {
            y[i] = x[i] * inv_rms;
        }
    }
}

void fast_silu_inplace_avx2(f32* x, u64 n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    u64 i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 neg_x = _mm256_sub_ps(zero, vx);
        const __m256 denom = _mm256_add_ps(one, fast_exp_ps(neg_x));
        _mm256_storeu_ps(x + i, _mm256_div_ps(vx, denom));
    }
    for (; i < n; ++i) {
        const f32 v = x[i];
        x[i] = v / (1.0f + std::exp(-v));
    }
}

void swiglu_avx2(const f32* gate, const f32* up, f32* y, u64 n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    u64 i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vg = _mm256_loadu_ps(gate + i);
        const __m256 vu = _mm256_loadu_ps(up + i);
        const __m256 neg_g = _mm256_sub_ps(zero, vg);
        const __m256 sig = _mm256_div_ps(vg, _mm256_add_ps(one, fast_exp_ps(neg_g)));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(sig, vu));
    }
    for (; i < n; ++i) {
        const f32 g = gate[i];
        y[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

void gemv_f32_avx2(const f32* W, const f32* x, f32* y, u64 rows, u64 cols) {
    for (u64 r = 0; r < rows; ++r) {
        y[r] = dot_f32_avx2(W + r * cols, x, cols);
    }
}

f32 vec_dot_q4_0_f32_avx2(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ4_0*>(vx);
    const u64 nb = n / kQK4_0;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);
    __m256 total_acc = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        const BlockQ4_0& blk = blocks[b];
        const __m256 vd = _mm256_set1_ps(f16_to_f32_avx(blk.d));
        const f32* yb = y + b * kQK4_0;

        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
        const __m128i q_lo = _mm_sub_epi8(_mm_and_si128(qs, mask_lo), bias8);
        const __m128i q_hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo), bias8);

        const __m256 acc0 = dot_i8x16_ps(q_lo, yb + 0);
        const __m256 acc1 = dot_i8x16_ps(q_hi, yb + 16);
        total_acc = _mm256_fmadd_ps(vd, _mm256_add_ps(acc0, acc1), total_acc);
    }

    return hsum_ps(total_acc);
}

f32 vec_dot_q8_0_f32_avx2(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ8_0*>(vx);
    const u64 nb = n / kQK8_0;
    __m256 total_acc = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        const BlockQ8_0& blk = blocks[b];
        const __m256 vd = _mm256_set1_ps(f16_to_f32_avx(blk.d));
        const f32* yb = y + b * kQK8_0;

        const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 0));
        const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16));

        __m256 acc0 = dot_i8x16_ps(q_lo, yb + 0);
        __m256 acc1 = dot_i8x16_ps(q_hi, yb + 16);
        total_acc = _mm256_fmadd_ps(vd, _mm256_add_ps(acc0, acc1), total_acc);
    }

    return hsum_ps(total_acc);
}

f32 vec_dot_q4_k_f32_avx2(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ4_K*>(vx);
    const u64 nb = n / kQK_K;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = blocks[b];
        const f32 d = f16_to_f32_avx(blk.d);
        const f32 dmin = f16_to_f32_avx(blk.dmin);

        i32 sc[8]{};
        i32 m[8]{};
        unpack_q4_k_scales(blk.scales, sc, m);

        const f32* yb = y + b * kQK_K;
        const u8* q = blk.qs;
        u32 is = 0;

        for (u64 j = 0; j < kQK_K; j += 64) {
            const __m256i qbits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
            const __m256i q_lo = _mm256_and_si256(qbits, mask_lo);
            const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(qbits, 4), mask_lo);

            __m256 qy_lo = _mm256_setzero_ps();
            __m256 sy_lo = _mm256_setzero_ps();
            fma_u8x16_ps(_mm256_castsi256_si128(q_lo), yb + j + 0, qy_lo, sy_lo);
            fma_u8x16_ps(_mm256_extracti128_si256(q_lo, 1), yb + j + 16, qy_lo, sy_lo);

            __m256 qy_hi = _mm256_setzero_ps();
            __m256 sy_hi = _mm256_setzero_ps();
            fma_u8x16_ps(_mm256_castsi256_si128(q_hi), yb + j + 32, qy_hi, sy_hi);
            fma_u8x16_ps(_mm256_extracti128_si256(q_hi, 1), yb + j + 48, qy_hi, sy_hi);

            const __m256 vd1 = _mm256_set1_ps(d * static_cast<f32>(sc[is]));
            const __m256 vm1 = _mm256_set1_ps(dmin * static_cast<f32>(m[is]));
            const __m256 vd2 = _mm256_set1_ps(d * static_cast<f32>(sc[is + 1]));
            const __m256 vm2 = _mm256_set1_ps(dmin * static_cast<f32>(m[is + 1]));

            total_acc = _mm256_fmadd_ps(vd1, qy_lo, total_acc);
            total_acc = _mm256_fnmadd_ps(vm1, sy_lo, total_acc);
            total_acc = _mm256_fmadd_ps(vd2, qy_hi, total_acc);
            total_acc = _mm256_fnmadd_ps(vm2, sy_hi, total_acc);

            q += 32;
            is += 2;
        }
    }

    return hsum_ps(total_acc);
}

f32 vec_dot_q6_k_f32_avx2(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ6_K*>(vx);
    const u64 nb = n / kQK_K;
    const __m256i mask4 = _mm256_set1_epi8(0x0F);
    const __m256i mask2 = _mm256_set1_epi8(0x03);
    const __m256i bias32 = _mm256_set1_epi8(32);
    __m256 total_acc = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        const BlockQ6_K& blk = blocks[b];
        const f32 d = f16_to_f32_avx(blk.d);
        const f32* yb = y + b * kQK_K;

        const u8* ql = blk.ql;
        const u8* qh = blk.qh;
        const i8* sc = blk.scales;

        for (u64 half = 0; half < kQK_K; half += 128) {
            const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 0));
            const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + 32));
            const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));

            const __m256i q1 = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(ql0, mask4),
                                _mm256_slli_epi16(_mm256_and_si256(qh0, mask2), 4)),
                bias32);
            const __m256i q2 = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(ql1, mask4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask2), 4)),
                bias32);
            const __m256i q3 = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 4), mask2), 4)),
                bias32);
            const __m256i q4 = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask4),
                                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh0, 6), mask2), 4)),
                bias32);

            const __m256i vecs[4] = {q1, q2, q3, q4};
            for (u64 k = 0; k < 4; ++k) {
                const f32* yk = yb + half + k * 32;
                const __m256 ds0 = _mm256_set1_ps(d * static_cast<f32>(sc[2 * k + 0]));
                const __m256 ds1 = _mm256_set1_ps(d * static_cast<f32>(sc[2 * k + 1]));

                const __m256 sum0 = dot_i8x16_ps(_mm256_castsi256_si128(vecs[k]), yk + 0);
                const __m256 sum1 = dot_i8x16_ps(_mm256_extracti128_si256(vecs[k], 1), yk + 16);

                total_acc = _mm256_fmadd_ps(ds0, sum0, total_acc);
                total_acc = _mm256_fmadd_ps(ds1, sum1, total_acc);
            }

            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    return hsum_ps(total_acc);
}

f32 vec_dot_iq4_nl_f32_avx2(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockIQ4_NL*>(vx);
    const u64 nb = n / kQK4_NL;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL.data()));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        const BlockIQ4_NL& blk = blocks[b];
        const __m256 vd = _mm256_set1_ps(f16_to_f32_avx(blk.d));
        const f32* yb = y + b * kQK4_NL;

        const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
        const __m128i idx_lo = _mm_and_si128(qs, mask_lo);
        const __m128i idx_hi = _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo);

        const __m128i val_lo = _mm_shuffle_epi8(lut, idx_lo);
        const __m128i val_hi = _mm_shuffle_epi8(lut, idx_hi);

        const __m256 acc0 = dot_i8x16_ps(val_lo, yb + 0);
        const __m256 acc1 = dot_i8x16_ps(val_hi, yb + 16);

        total_acc = _mm256_fmadd_ps(vd, _mm256_add_ps(acc0, acc1), total_acc);
    }

    return hsum_ps(total_acc);
}

Status gemv_quant_avx2(
    ThreadPool& pool,
    u32 ggml_type_id,
    const u8* W,
    const f32* x,
    f32* y,
    u64 rows,
    u64 cols) {
    if (rows == 0 || cols == 0) {
        return Status::ok();
    }
    if (W == nullptr || x == nullptr || y == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "gemv_quant_avx2: null pointer");
    }

    const u64 row_bytes = ggml_row_bytes(ggml_type_id, cols);
    if (row_bytes == 0) {
        return Status::error(StatusCode::UnsupportedFormat, "gemv_quant_avx2: unsupported ggml_type_id");
    }

    switch (ggml_type_id) {
        case kGGMLTypeF32: {
            const u64 num_groups = (rows + 3) / 4;
            pool.parallel_for(0, num_groups, [&](u64 g) {
                const u64 r0 = g * 4;
                if (r0 + 4 <= rows) {
                    dot_f32_4rows_avx2(W + r0 * row_bytes, row_bytes, x, cols, y + r0);
                } else {
                    for (u64 r = r0; r < rows; ++r) {
                        y[r] = dot_f32_avx2(reinterpret_cast<const f32*>(W + r * row_bytes), x, cols);
                    }
                }
            });
            return Status::ok();
        }

        case kGGMLTypeF16:
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_f16_f32_avx2(W + r * row_bytes, x, cols);
            });
            return Status::ok();

        case kGGMLTypeBF16: {
            const u64 num_groups = (rows + 3) / 4;
            pool.parallel_for(0, num_groups, [&](u64 g) {
                const u64 r0 = g * 4;
                if (r0 + 4 <= rows) {
                    vec_dot_bf16_f32_4rows_avx2(W + r0 * row_bytes, row_bytes, x, cols, y + r0);
                } else {
                    for (u64 r = r0; r < rows; ++r) {
                        y[r] = vec_dot_bf16_f32_avx2(W + r * row_bytes, x, cols);
                    }
                }
            });
            return Status::ok();
        }

        case kGGMLTypeQ4_0: {
            if (cols % kQK4_0 != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q4_0 cols must be a multiple of 32");
            }
            const u64 num_groups = (rows + 3) / 4;
            pool.parallel_for(0, num_groups, [&](u64 g) {
                const u64 r0 = g * 4;
                if (r0 + 4 <= rows) {
                    vec_dot_q4_0_f32_4rows_avx2(W + r0 * row_bytes, row_bytes, x, cols, y + r0);
                } else {
                    for (u64 r = r0; r < rows; ++r) {
                        y[r] = vec_dot_q4_0_f32_avx2(W + r * row_bytes, x, cols);
                    }
                }
            });
            return Status::ok();
        }

        case kGGMLTypeQ8_0: {
            if (cols % kQK8_0 != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q8_0 cols must be a multiple of 32");
            }
            const u64 num_groups = (rows + 3) / 4;
            pool.parallel_for(0, num_groups, [&](u64 g) {
                const u64 r0 = g * 4;
                if (r0 + 4 <= rows) {
                    vec_dot_q8_0_f32_4rows_avx2(W + r0 * row_bytes, row_bytes, x, cols, y + r0);
                } else {
                    for (u64 r = r0; r < rows; ++r) {
                        y[r] = vec_dot_q8_0_f32_avx2(W + r * row_bytes, x, cols);
                    }
                }
            });
            return Status::ok();
        }

        case kGGMLTypeQ4_K: {
            if (cols % kQK_K != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q4_K cols must be a multiple of 256");
            }
            thread_local std::vector<u8> tl_q8k_buf;
            const u64 needed = q8_k_buffer_bytes(cols);
            if (tl_q8k_buf.size() < needed) {
                tl_q8k_buf.resize(static_cast<size_t>(needed));
            }
            quantize_row_q8_k_avx2(x, tl_q8k_buf.data(), cols);
            const u8* q8k_ptr = tl_q8k_buf.data();

            const u64 num_groups = (rows + 3) / 4;
            pool.parallel_for(0, num_groups, [&](u64 g) {
                const u64 r0 = g * 4;
                if (r0 + 4 <= rows) {
                    vec_dot_q4_k_q8_k_4rows_avx2(
                        W + r0 * row_bytes, row_bytes, q8k_ptr, cols, y + r0);
                } else {
                    for (u64 r = r0; r < rows; ++r) {
                        y[r] = vec_dot_q4_k_q8_k_avx2(W + r * row_bytes, q8k_ptr, cols);
                    }
                }
            });
            return Status::ok();
        }

        case kGGMLTypeQ6_K:
            if (cols % kQK_K != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q6_K cols must be a multiple of 256");
            }
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_q6_k_f32_avx2(W + r * row_bytes, x, cols);
            });
            return Status::ok();

        case kGGMLTypeIQ4_NL:
            if (cols % kQK4_NL != 0) {
                return Status::error(StatusCode::InvalidArgument, "IQ4_NL cols must be a multiple of 32");
            }
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_iq4_nl_f32_avx2(W + r * row_bytes, x, cols);
            });
            return Status::ok();

        default:
            return Status::error(StatusCode::UnsupportedFormat, "gemv_quant_avx2: unsupported ggml_type_id");
    }
}

Status gemm_quant_avx2(
    ThreadPool& pool,
    u32 ggml_type_id,
    const u8* W,
    const f32* X_batch,
    f32* Y_batch,
    u64 batch_m,
    u64 rows,
    u64 cols) {
    if (batch_m == 0 || rows == 0 || cols == 0) {
        return Status::ok();
    }
    if (W == nullptr || X_batch == nullptr || Y_batch == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "gemm_quant_avx2: null pointer");
    }
    if (batch_m == 1) {
        return gemv_quant_avx2(pool, ggml_type_id, W, X_batch, Y_batch, rows, cols);
    }

    const u64 row_bytes = ggml_row_bytes(ggml_type_id, cols);
    if (row_bytes == 0) {
        return Status::error(StatusCode::UnsupportedFormat, "gemm_quant_avx2: unsupported ggml_type_id");
    }

    switch (ggml_type_id) {
        case kGGMLTypeF32:
            pool.parallel_for_range(0, rows, [&](u64 r_begin, u64 r_end) {
                for (u64 r = r_begin; r < r_end; ++r) {
                    const f32* w_row = reinterpret_cast<const f32*>(W + r * row_bytes);
                    for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                        const u64 mt = (std::min)(u64{4}, batch_m - m0);
                        dot_f32_m_tokens_avx2(
                            w_row,
                            X_batch + m0 * cols,
                            cols,
                            mt,
                            Y_batch + m0 * rows + r,
                            rows);
                    }
                }
            });
            return Status::ok();

        case kGGMLTypeBF16:
            pool.parallel_for_range(0, rows, [&](u64 r_begin, u64 r_end) {
                for (u64 r = r_begin; r < r_end; ++r) {
                    const u16* w_row = reinterpret_cast<const u16*>(W + r * row_bytes);
                    for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                        const u64 mt = (std::min)(u64{4}, batch_m - m0);
                        vec_dot_bf16_m_tokens_avx2(
                            w_row,
                            X_batch + m0 * cols,
                            cols,
                            mt,
                            Y_batch + m0 * rows + r,
                            rows);
                    }
                }
            });
            return Status::ok();

        case kGGMLTypeQ8_0:
            if (cols % kQK8_0 != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q8_0 cols must be a multiple of 32");
            }
            pool.parallel_for_range(0, rows, [&](u64 r_begin, u64 r_end) {
                for (u64 r = r_begin; r < r_end; ++r) {
                    const BlockQ8_0* w_row = reinterpret_cast<const BlockQ8_0*>(W + r * row_bytes);
                    for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                        const u64 mt = (std::min)(u64{4}, batch_m - m0);
                        vec_dot_q8_0_m_tokens_avx2(
                            w_row,
                            X_batch + m0 * cols,
                            cols,
                            mt,
                            Y_batch + m0 * rows + r,
                            rows);
                    }
                }
            });
            return Status::ok();

        case kGGMLTypeQ4_0:
            if (cols % kQK4_0 != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q4_0 cols must be a multiple of 32");
            }
            pool.parallel_for_range(0, rows, [&](u64 r_begin, u64 r_end) {
                for (u64 r = r_begin; r < r_end; ++r) {
                    const BlockQ4_0* w_row = reinterpret_cast<const BlockQ4_0*>(W + r * row_bytes);
                    for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                        const u64 mt = (std::min)(u64{4}, batch_m - m0);
                        vec_dot_q4_0_m_tokens_avx2(
                            w_row,
                            X_batch + m0 * cols,
                            cols,
                            mt,
                            Y_batch + m0 * rows + r,
                            rows);
                    }
                }
            });
            return Status::ok();

        case kGGMLTypeQ4_K: {
            if (cols % kQK_K != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q4_K cols must be a multiple of 256");
            }
            const u64 q8k_row_bytes = q8_k_buffer_bytes(cols);
            const u64 total_q8k_bytes = batch_m * q8k_row_bytes;
            thread_local std::vector<u8> tl_q8k_batch;
            if (tl_q8k_batch.size() < total_q8k_bytes) {
                tl_q8k_batch.resize(static_cast<size_t>(total_q8k_bytes));
            }
            u8* q8k_base = tl_q8k_batch.data();
            if (batch_m >= 4) {
                pool.parallel_for(0, batch_m, [&](u64 m) {
                    quantize_row_q8_k_avx2(X_batch + m * cols, q8k_base + m * q8k_row_bytes, cols);
                });
            } else {
                for (u64 m = 0; m < batch_m; ++m) {
                    quantize_row_q8_k_avx2(X_batch + m * cols, q8k_base + m * q8k_row_bytes, cols);
                }
            }

            pool.parallel_for_range(0, rows, [&](u64 r_begin, u64 r_end) {
                for (u64 r = r_begin; r < r_end; ++r) {
                    const u8* w_bytes = W + r * row_bytes;
                    const BlockQ4_K* w_blocks = reinterpret_cast<const BlockQ4_K*>(w_bytes);
                    for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                        const u64 mt = (std::min)(u64{4}, batch_m - m0);
                        const u8* q8k_tile = q8k_base + m0 * q8k_row_bytes;
                        if (mt == 1) {
                            Y_batch[m0 * rows + r] = vec_dot_q4_k_q8_k_avx2(w_bytes, q8k_tile, cols);
                        } else {
                            vec_dot_q4_k_q8_k_m_tokens_avx2(
                                w_blocks,
                                q8k_tile,
                                q8k_row_bytes,
                                cols,
                                mt,
                                Y_batch + m0 * rows + r,
                                rows);
                        }
                    }
                }
            });
            return Status::ok();
        }

        case kGGMLTypeF16:
        case kGGMLTypeQ6_K:
        case kGGMLTypeIQ4_NL:
            for (u64 m = 0; m < batch_m; ++m) {
                const Status st = gemv_quant_avx2(
                    pool, ggml_type_id, W, X_batch + m * cols, Y_batch + m * rows, rows, cols);
                if (!st.is_ok()) return st;
            }
            return Status::ok();

        default:
            return Status::error(StatusCode::UnsupportedFormat, "gemm_quant_avx2: unsupported ggml_type_id");
    }
}

}  // namespace wininfer::cpu
