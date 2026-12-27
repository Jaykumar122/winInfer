// Owner: Agent C (CPU TurboCore)

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/quant/quant_decode.hpp"
#include "wininfer/quant/quant_types.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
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

inline void dot_f32_3rows_m_tokens_avx2(
    const f32* w_row0,
    const f32* w_row1,
    const f32* w_row2,
    const f32* X_tile,
    u64 cols,
    u64 mt,
    f32* out_m0,
    f32* out_m1,
    f32* out_m2,
    u64 out_stride) noexcept {
    __m256 acc0[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };
    __m256 acc1[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };
    __m256 acc2[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };

    u64 i = 0;
    for (; i + 8 <= cols; i += 8) {
        if (i + 64 <= cols) {
            _mm_prefetch(reinterpret_cast<const char*>(w_row0 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w_row1 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w_row2 + i + 64), _MM_HINT_T0);
        }
        const __m256 vw0 = _mm256_loadu_ps(w_row0 + i);
        const __m256 vw1 = _mm256_loadu_ps(w_row1 + i);
        const __m256 vw2 = _mm256_loadu_ps(w_row2 + i);
        for (u64 t = 0; t < mt; ++t) {
            const __m256 vx = _mm256_loadu_ps(X_tile + t * cols + i);
            acc0[t] = _mm256_fmadd_ps(vw0, vx, acc0[t]);
            acc1[t] = _mm256_fmadd_ps(vw1, vx, acc1[t]);
            acc2[t] = _mm256_fmadd_ps(vw2, vx, acc2[t]);
        }
    }

    f32 sums0[4]{}, sums1[4]{}, sums2[4]{};
    for (u64 t = 0; t < mt; ++t) {
        sums0[t] = hsum_ps(acc0[t]);
        sums1[t] = hsum_ps(acc1[t]);
        sums2[t] = hsum_ps(acc2[t]);
    }
    for (; i < cols; ++i) {
        const f32 w0 = w_row0[i];
        const f32 w1 = w_row1[i];
        const f32 w2 = w_row2[i];
        for (u64 t = 0; t < mt; ++t) {
            const f32 xv = X_tile[t * cols + i];
            sums0[t] += w0 * xv;
            sums1[t] += w1 * xv;
            sums2[t] += w2 * xv;
        }
    }
    for (u64 t = 0; t < mt; ++t) {
        out_m0[t * out_stride] = sums0[t];
        out_m1[t * out_stride] = sums1[t];
        out_m2[t * out_stride] = sums2[t];
    }
}

inline void dot_f32_2rows_m_tokens_avx2(
    const f32* w_row0,
    const f32* w_row1,
    const f32* X_tile,
    u64 cols,
    u64 mt,
    f32* out_m0,
    f32* out_m1,
    u64 out_stride) noexcept {
    __m256 acc0[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };
    __m256 acc1[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };

    u64 i = 0;
    for (; i + 8 <= cols; i += 8) {
        if (i + 64 <= cols) {
            _mm_prefetch(reinterpret_cast<const char*>(w_row0 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w_row1 + i + 64), _MM_HINT_T0);
        }
        const __m256 vw0 = _mm256_loadu_ps(w_row0 + i);
        const __m256 vw1 = _mm256_loadu_ps(w_row1 + i);
        for (u64 t = 0; t < mt; ++t) {
            const __m256 vx = _mm256_loadu_ps(X_tile + t * cols + i);
            acc0[t] = _mm256_fmadd_ps(vw0, vx, acc0[t]);
            acc1[t] = _mm256_fmadd_ps(vw1, vx, acc1[t]);
        }
    }

    f32 sums0[4]{}, sums1[4]{};
    for (u64 t = 0; t < mt; ++t) {
        sums0[t] = hsum_ps(acc0[t]);
        sums1[t] = hsum_ps(acc1[t]);
    }
    for (; i < cols; ++i) {
        const f32 w0 = w_row0[i];
        const f32 w1 = w_row1[i];
        for (u64 t = 0; t < mt; ++t) {
            const f32 xv = X_tile[t * cols + i];
            sums0[t] += w0 * xv;
            sums1[t] += w1 * xv;
        }
    }
    for (u64 t = 0; t < mt; ++t) {
        out_m0[t * out_stride] = sums0[t];
        out_m1[t * out_stride] = sums1[t];
    }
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

inline PrefetchPolicy resolve_prefetch_policy(PrefetchPolicy p) noexcept {
    if (p == PrefetchPolicy::Auto) {
        return PrefetchPolicy::Moderate;
    }
    return p;
}

inline GemmBackend resolve_gemm_backend(GemmBackend b) noexcept {
    if (b == GemmBackend::Auto) {
        return GemmBackend::Tiled4x8;
    }
    return b;
}

inline void prefetch_q4k_block(
    const BlockQ4_K* base,
    u64 b,
    u64 nb,
    PrefetchPolicy policy) noexcept {
    switch (policy) {
        case PrefetchPolicy::None:
            return;
        case PrefetchPolicy::Conservative:
            if (b + 1 < nb) {
                const char* p = reinterpret_cast<const char*>(base + b + 1);
                _mm_prefetch(p, _MM_HINT_T0);
                _mm_prefetch(p + 64, _MM_HINT_T0);
            }
            return;
        case PrefetchPolicy::Moderate:
        case PrefetchPolicy::Auto:
            if (b + 2 < nb) {
                const char* p = reinterpret_cast<const char*>(base + b + 2);
                _mm_prefetch(p, _MM_HINT_T0);
                _mm_prefetch(p + 64, _MM_HINT_T0);
                _mm_prefetch(p + 128, _MM_HINT_T0);
            }
            return;
        case PrefetchPolicy::Aggressive:
            if (b + 4 < nb) {
                const char* p4 = reinterpret_cast<const char*>(base + b + 4);
                _mm_prefetch(p4, _MM_HINT_T1);
                _mm_prefetch(p4 + 64, _MM_HINT_T1);
                _mm_prefetch(p4 + 128, _MM_HINT_T1);
            }
            if (b + 1 < nb) {
                const char* p1 = reinterpret_cast<const char*>(base + b + 1);
                _mm_prefetch(p1, _MM_HINT_T0);
                _mm_prefetch(p1 + 64, _MM_HINT_T0);
                _mm_prefetch(p1 + 128, _MM_HINT_T0);
            }
            return;
    }
}

// Local scalar reference dot product for Q4_K (used by GemmBackend::Reference).
inline f32 vec_dot_q4_k_f32_scalar_ref(const BlockQ4_K* w_blocks, const f32* y, u64 cols) noexcept {
    const u64 nb = cols / kQK_K;
    f32 sum = 0.0f;
    for (u64 b = 0; b < nb; ++b) {
        const BlockQ4_K& xb = w_blocks[b];
        const f32 d = f16_to_f32_avx(xb.d);
        const f32 dmin = f16_to_f32_avx(xb.dmin);
        i32 sc[8]{};
        i32 m[8]{};
        unpack_q4_k_scales(xb.scales, sc, m);
        const f32* yb = y + b * kQK_K;
        for (u32 j = 0; j < 4; ++j) {
            const f32 s_lo = d * static_cast<f32>(sc[2 * j]);
            const f32 m_lo = dmin * static_cast<f32>(m[2 * j]);
            const f32 s_hi = d * static_cast<f32>(sc[2 * j + 1]);
            const f32 m_hi = dmin * static_cast<f32>(m[2 * j + 1]);
            const u8* qs = xb.qs + j * 32;
            const f32* y_lo = yb + j * 64;
            const f32* y_hi = yb + j * 64 + 32;
            for (u32 l = 0; l < 32; ++l) {
                const f32 q0 = static_cast<f32>(qs[l] & 0x0F);
                const f32 q1 = static_cast<f32>(qs[l] >> 4);
                sum += (s_lo * q0 - m_lo) * y_lo[l];
                sum += (s_hi * q1 - m_hi) * y_hi[l];
            }
        }
    }
    return sum;
}

// Campaign 041: Single-pass 2-row x MT-token BF16 x F32 dot product (MT in 1..4).
// Eliminates the 2x BF16 weight read/conversion in vec_dot_bf16_4rows_m_tokens_reg_avx2
// when mt in {3, 4} (e.g. ssm_beta_alpha [64, 2048] across 30 DeltaNet layers)
// while keeping 2*MT <= 8 YMM accumulators pinned with zero spills on Zen 2.
// Campaign 059 Part 2: HyperConn BF16 prefetch mode
// 0 = legacy (i+64 T0), 1 = off, 2 = nta256 (i+128 NTA), 3 = nta512 (i+256 NTA)
inline int hc_prefetch_c059_mode() noexcept {
    static const int mode = []() {
        const char* v = std::getenv("WININFER_HC_PREFETCH_C059");
        if (v == nullptr) return 0;
        if (std::strcmp(v, "off") == 0) return 1;
        if (std::strcmp(v, "nta256") == 0) return 2;
        if (std::strcmp(v, "nta512") == 0) return 3;
        return 0;
    }();
    return mode;
}

template <u64 MT>
inline void vec_dot_bf16_2rows_mt_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* X_tile,
    u64 cols,
    f32* out_base,
    u64 out_stride) noexcept {
    static_assert(MT >= 1 && MT <= 4, "MT must be in [1, 4]");
    const u16* w0 = reinterpret_cast<const u16*>(w_base + 0 * row_bytes);
    const u16* w1 = reinterpret_cast<const u16*>(w_base + 1 * row_bytes);

    __m256 a0[MT];
    __m256 a1[MT];
    for (u64 m = 0; m < MT; ++m) {
        a0[m] = _mm256_setzero_ps();
        a1[m] = _mm256_setzero_ps();
    }

    const int hc_pf = hc_prefetch_c059_mode();
    u64 i = 0;
    for (; i + 8 <= cols; i += 8) {
        if (hc_pf == 0 && i + 64 < cols) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 64), _MM_HINT_T0);
        } else if (hc_pf == 2 && i + 128 < cols) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 128), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 128), _MM_HINT_NTA);
        } else if (hc_pf == 3 && i + 256 < cols) {
            _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 256), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 256), _MM_HINT_NTA);
        }
        const __m256 vw0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + i))), 16));
        const __m256 vw1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + i))), 16));
        for (u64 m = 0; m < MT; ++m) {
            const __m256 vx = _mm256_loadu_ps(X_tile + m * cols + i);
            a0[m] = _mm256_fmadd_ps(vw0, vx, a0[m]);
            a1[m] = _mm256_fmadd_ps(vw1, vx, a1[m]);
        }
    }

    f32 s0[MT]{};
    f32 s1[MT]{};
    for (u64 m = 0; m < MT; ++m) {
        s0[m] = hsum_ps(a0[m]);
        s1[m] = hsum_ps(a1[m]);
    }
    for (; i < cols; ++i) {
        const f32 fw0 = bf16_to_fp32(w0[i]);
        const f32 fw1 = bf16_to_fp32(w1[i]);
        for (u64 m = 0; m < MT; ++m) {
            const f32 xv = X_tile[m * cols + i];
            s0[m] += fw0 * xv;
            s1[m] += fw1 * xv;
        }
    }
    for (u64 m = 0; m < MT; ++m) {
        f32* om = out_base + m * out_stride;
        om[0] = s0[m];
        om[1] = s1[m];
    }
}

inline bool is_singlepass_bf16_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_SINGLEPASS_BF16");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

// Fast 4-row x mt-token BF16 kernel keeping __m256 accumulators in registers (2 tokens at a time).
inline void vec_dot_bf16_4rows_m_tokens_reg_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* X_tile,
    u64 cols,
    u64 mt,
    f32* out_base,
    u64 out_stride) noexcept {
    const u16* w0 = reinterpret_cast<const u16*>(w_base + 0 * row_bytes);
    const u16* w1 = reinterpret_cast<const u16*>(w_base + 1 * row_bytes);
    const u16* w2 = reinterpret_cast<const u16*>(w_base + 2 * row_bytes);
    const u16* w3 = reinterpret_cast<const u16*>(w_base + 3 * row_bytes);

    for (u64 t0 = 0; t0 < mt; t0 += 2) {
        const u64 nt = (std::min)(u64{2}, mt - t0);
        __m256 a00 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps();
        __m256 a20 = _mm256_setzero_ps(), a30 = _mm256_setzero_ps();
        __m256 a01 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m256 a21 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
        const f32* x0 = X_tile + t0 * cols;
        const f32* x1 = X_tile + (t0 + 1) * cols;

        u64 i = 0;
        for (; i + 8 <= cols; i += 8) {
            if (i + 64 < cols) {
                _mm_prefetch(reinterpret_cast<const char*>(w0 + i + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w1 + i + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w2 + i + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(w3 + i + 64), _MM_HINT_T0);
            }
            const __m256 vw0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + i))), 16));
            const __m256 vw1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + i))), 16));
            const __m256 vw2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + i))), 16));
            const __m256 vw3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + i))), 16));
            const __m256 vx0 = _mm256_loadu_ps(x0 + i);
            a00 = _mm256_fmadd_ps(vw0, vx0, a00);
            a10 = _mm256_fmadd_ps(vw1, vx0, a10);
            a20 = _mm256_fmadd_ps(vw2, vx0, a20);
            a30 = _mm256_fmadd_ps(vw3, vx0, a30);
            if (nt == 2) {
                const __m256 vx1 = _mm256_loadu_ps(x1 + i);
                a01 = _mm256_fmadd_ps(vw0, vx1, a01);
                a11 = _mm256_fmadd_ps(vw1, vx1, a11);
                a21 = _mm256_fmadd_ps(vw2, vx1, a21);
                a31 = _mm256_fmadd_ps(vw3, vx1, a31);
            }
        }
        f32 s00 = hsum_ps(a00), s10 = hsum_ps(a10), s20 = hsum_ps(a20), s30 = hsum_ps(a30);
        f32 s01 = hsum_ps(a01), s11 = hsum_ps(a11), s21 = hsum_ps(a21), s31 = hsum_ps(a31);
        for (; i < cols; ++i) {
            const f32 fw0 = bf16_to_fp32(w0[i]), fw1 = bf16_to_fp32(w1[i]);
            const f32 fw2 = bf16_to_fp32(w2[i]), fw3 = bf16_to_fp32(w3[i]);
            const f32 xv0 = x0[i];
            s00 += fw0 * xv0; s10 += fw1 * xv0; s20 += fw2 * xv0; s30 += fw3 * xv0;
            if (nt == 2) {
                const f32 xv1 = x1[i];
                s01 += fw0 * xv1; s11 += fw1 * xv1; s21 += fw2 * xv1; s31 += fw3 * xv1;
            }
        }
        f32* o0 = out_base + t0 * out_stride;
        o0[0] = s00; o0[1] = s10; o0[2] = s20; o0[3] = s30;
        if (nt == 2) {
            f32* o1 = out_base + (t0 + 1) * out_stride;
            o1[0] = s01; o1[1] = s11; o1[2] = s21; o1[3] = s31;
        }
    }
}

// 4-row x mt-token Q8_0 microkernel keeping 8 __m256 accumulators in registers (2 tokens per pass).
// Campaign 037: Single-pass 2-row x MT-token Q8_0 x F32 dot product (MT in 1..4).
// Eliminates the 2x weight read in vec_dot_q8_0_4rows_m_tokens_avx2 when mt in {3, 4}
// (cuts DeltaNet attn_qkv_gate + ssm_out Q8_0 weight reads by 1,020 MiB per MTP K=2
// verify step) while keeping 2*MT <= 8 YMM accumulators pinned with zero spills on Zen 2.
// Campaign 058 Part 2b: Q8_0 dense projection prefetch mode
// 0 = legacy (b+4 T0), 1 = off (no SW PF), 2 = nta256 (256B ahead NTA)
inline int q8_prefetch_c058_mode() noexcept {
    static const int mode = []() {
        const char* v = std::getenv("WININFER_Q8_PREFETCH_C058");
        if (v == nullptr) return 0;
        if (std::strcmp(v, "off") == 0) return 1;
        if (std::strcmp(v, "nta256") == 0) return 2;
        return 0;
    }();
    return mode;
}

template <u64 MT>
inline void vec_dot_q8_0_2rows_mt_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* X_tile,
    u64 cols,
    f32* out_base,
    u64 out_stride) noexcept {
    static_assert(MT >= 1 && MT <= 4, "MT must be in [1, 4]");
    const u64 nb = cols / kQK8_0;
    const BlockQ8_0* r0 = reinterpret_cast<const BlockQ8_0*>(w_base + 0 * row_bytes);
    const BlockQ8_0* r1 = reinterpret_cast<const BlockQ8_0*>(w_base + 1 * row_bytes);

    __m256 tot0[MT];
    __m256 tot1[MT];
    for (u64 m = 0; m < MT; ++m) {
        tot0[m] = _mm256_setzero_ps();
        tot1[m] = _mm256_setzero_ps();
    }

    const int q8_pf = q8_prefetch_c058_mode();
    for (u64 b = 0; b < nb; ++b) {
        if (q8_pf == 0 && b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
        } else if (q8_pf == 2 && b + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 8), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 8), _MM_HINT_NTA);
        }
        const u64 off = b * kQK8_0;

        const __m256 vd0 = _mm256_set1_ps(f16_to_f32_avx(r0[b].d));
        const __m128i q0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 0));
        const __m128i q0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16));
        const __m256 f0_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_lo));
        const __m256 f0_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_lo, 8)));
        const __m256 f0_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_hi));
        const __m256 f0_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_hi, 8)));

        const __m256 vd1 = _mm256_set1_ps(f16_to_f32_avx(r1[b].d));
        const __m128i q1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 0));
        const __m128i q1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 16));
        const __m256 f1_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_lo));
        const __m256 f1_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_lo, 8)));
        const __m256 f1_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_hi));
        const __m256 f1_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_hi, 8)));

        for (u64 m = 0; m < MT; ++m) {
            const f32* xm = X_tile + m * cols + off;
            const __m256 x0 = _mm256_loadu_ps(xm + 0);
            const __m256 x1 = _mm256_loadu_ps(xm + 8);
            const __m256 x2 = _mm256_loadu_ps(xm + 16);
            const __m256 x3 = _mm256_loadu_ps(xm + 24);

            __m256 a0 = _mm256_mul_ps(f0_0, x0);
            a0 = _mm256_fmadd_ps(f0_1, x1, a0);
            a0 = _mm256_fmadd_ps(f0_2, x2, a0);
            a0 = _mm256_fmadd_ps(f0_3, x3, a0);
            tot0[m] = _mm256_fmadd_ps(vd0, a0, tot0[m]);

            __m256 a1 = _mm256_mul_ps(f1_0, x0);
            a1 = _mm256_fmadd_ps(f1_1, x1, a1);
            a1 = _mm256_fmadd_ps(f1_2, x2, a1);
            a1 = _mm256_fmadd_ps(f1_3, x3, a1);
            tot1[m] = _mm256_fmadd_ps(vd1, a1, tot1[m]);
        }
    }

    for (u64 m = 0; m < MT; ++m) {
        f32* om = out_base + m * out_stride;
        om[0] = hsum_ps(tot0[m]);
        om[1] = hsum_ps(tot1[m]);
    }
}

inline bool is_singlepass_q8_0_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_SINGLEPASS_Q8_0");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

inline bool is_q8_0_lowspill_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_ENABLE_Q8_0_LOWSPILL");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

// Low-spill variant of vec_dot_q8_0_2rows_mt_avx2<MT>: dequantizes r0 then r1 sequentially
// per BlockQ8_0 so peak live YMMs <= 15 at MT=4 (<= 13 at MT=3), eliminating stack spills
// while preserving single-pass weight reads and bit-identical per-token accumulation.
template <u64 MT>
inline void vec_dot_q8_0_2rows_mt_lowspill_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* X_tile,
    u64 cols,
    f32* out_base,
    u64 out_stride) noexcept {
    static_assert(MT >= 1 && MT <= 4, "MT must be in [1, 4]");
    const u64 nb = cols / kQK8_0;
    const BlockQ8_0* r0 = reinterpret_cast<const BlockQ8_0*>(w_base + 0 * row_bytes);
    const BlockQ8_0* r1 = reinterpret_cast<const BlockQ8_0*>(w_base + 1 * row_bytes);

    __m256 tot0[MT];
    __m256 tot1[MT];
    for (u64 m = 0; m < MT; ++m) {
        tot0[m] = _mm256_setzero_ps();
        tot1[m] = _mm256_setzero_ps();
    }

    const int q8_pf = q8_prefetch_c058_mode();
    for (u64 b = 0; b < nb; ++b) {
        if (q8_pf == 0 && b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
        } else if (q8_pf == 2 && b + 8 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 8), _MM_HINT_NTA);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 8), _MM_HINT_NTA);
        }
        const u64 off = b * kQK8_0;

        {
            const __m256 vd0 = _mm256_set1_ps(f16_to_f32_avx(r0[b].d));
            const __m128i q0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 0));
            const __m128i q0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16));
            const __m256 f0_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_lo));
            const __m256 f0_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_lo, 8)));
            const __m256 f0_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_hi));
            const __m256 f0_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_hi, 8)));
            for (u64 m = 0; m < MT; ++m) {
                const f32* xm = X_tile + m * cols + off;
                __m256 a0 = _mm256_mul_ps(f0_0, _mm256_loadu_ps(xm + 0));
                a0 = _mm256_fmadd_ps(f0_1, _mm256_loadu_ps(xm + 8), a0);
                a0 = _mm256_fmadd_ps(f0_2, _mm256_loadu_ps(xm + 16), a0);
                a0 = _mm256_fmadd_ps(f0_3, _mm256_loadu_ps(xm + 24), a0);
                tot0[m] = _mm256_fmadd_ps(vd0, a0, tot0[m]);
            }
        }

        {
            const __m256 vd1 = _mm256_set1_ps(f16_to_f32_avx(r1[b].d));
            const __m128i q1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 0));
            const __m128i q1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 16));
            const __m256 f1_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_lo));
            const __m256 f1_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_lo, 8)));
            const __m256 f1_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_hi));
            const __m256 f1_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_hi, 8)));
            for (u64 m = 0; m < MT; ++m) {
                const f32* xm = X_tile + m * cols + off;
                __m256 a1 = _mm256_mul_ps(f1_0, _mm256_loadu_ps(xm + 0));
                a1 = _mm256_fmadd_ps(f1_1, _mm256_loadu_ps(xm + 8), a1);
                a1 = _mm256_fmadd_ps(f1_2, _mm256_loadu_ps(xm + 16), a1);
                a1 = _mm256_fmadd_ps(f1_3, _mm256_loadu_ps(xm + 24), a1);
                tot1[m] = _mm256_fmadd_ps(vd1, a1, tot1[m]);
            }
        }
    }

    for (u64 m = 0; m < MT; ++m) {
        f32* om = out_base + m * out_stride;
        om[0] = hsum_ps(tot0[m]);
        om[1] = hsum_ps(tot1[m]);
    }
}

inline void vec_dot_q8_0_4rows_m_tokens_avx2(
    const u8* w_base,
    u64 row_bytes,
    const f32* X_tile,
    u64 cols,
    u64 mt,
    f32* out_base,
    u64 out_stride) noexcept {
    const u64 nb = cols / kQK8_0;
    const BlockQ8_0* r0 = reinterpret_cast<const BlockQ8_0*>(w_base + 0 * row_bytes);
    const BlockQ8_0* r1 = reinterpret_cast<const BlockQ8_0*>(w_base + 1 * row_bytes);
    const BlockQ8_0* r2 = reinterpret_cast<const BlockQ8_0*>(w_base + 2 * row_bytes);
    const BlockQ8_0* r3 = reinterpret_cast<const BlockQ8_0*>(w_base + 3 * row_bytes);

    for (u64 t0 = 0; t0 < mt; t0 += 2) {
        const u64 nt = (std::min)(u64{2}, mt - t0);
        __m256 tot00 = _mm256_setzero_ps(), tot10 = _mm256_setzero_ps();
        __m256 tot20 = _mm256_setzero_ps(), tot30 = _mm256_setzero_ps();
        __m256 tot01 = _mm256_setzero_ps(), tot11 = _mm256_setzero_ps();
        __m256 tot21 = _mm256_setzero_ps(), tot31 = _mm256_setzero_ps();
        const f32* x0_base = X_tile + t0 * cols;
        const f32* x1_base = X_tile + (t0 + 1) * cols;

        for (u64 b = 0; b < nb; ++b) {
            if (b + 4 < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 4), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 4), _MM_HINT_T0);
            }
            const u64 off = b * kQK8_0;
            const __m256 x0_0 = _mm256_loadu_ps(x0_base + off + 0);
            const __m256 x0_1 = _mm256_loadu_ps(x0_base + off + 8);
            const __m256 x0_2 = _mm256_loadu_ps(x0_base + off + 16);
            const __m256 x0_3 = _mm256_loadu_ps(x0_base + off + 24);
            // Campaign 013: hoist token-1 X loads out of the 4-row loop (cuts X loads in half).
            const __m256 x1_0 = (nt == 2) ? _mm256_loadu_ps(x1_base + off + 0) : _mm256_setzero_ps();
            const __m256 x1_1 = (nt == 2) ? _mm256_loadu_ps(x1_base + off + 8) : _mm256_setzero_ps();
            const __m256 x1_2 = (nt == 2) ? _mm256_loadu_ps(x1_base + off + 16) : _mm256_setzero_ps();
            const __m256 x1_3 = (nt == 2) ? _mm256_loadu_ps(x1_base + off + 24) : _mm256_setzero_ps();
            const BlockQ8_0* blks[4] = {&r0[b], &r1[b], &r2[b], &r3[b]};
            __m256* t0_ptrs[4] = {&tot00, &tot10, &tot20, &tot30};
            __m256* t1_ptrs[4] = {&tot01, &tot11, &tot21, &tot31};
            for (u32 k = 0; k < 4; ++k) {
                const __m256 vd = _mm256_set1_ps(f16_to_f32_avx(blks[k]->d));
                const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[k]->qs + 0));
                const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blks[k]->qs + 16));
                const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo));
                const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8)));
                const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi));
                const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8)));
                __m256 acc0 = _mm256_mul_ps(f0, x0_0);
                acc0 = _mm256_fmadd_ps(f1, x0_1, acc0);
                acc0 = _mm256_fmadd_ps(f2, x0_2, acc0);
                acc0 = _mm256_fmadd_ps(f3, x0_3, acc0);
                *t0_ptrs[k] = _mm256_fmadd_ps(vd, acc0, *t0_ptrs[k]);
                if (nt == 2) {
                    __m256 acc1 = _mm256_mul_ps(f0, x1_0);
                    acc1 = _mm256_fmadd_ps(f1, x1_1, acc1);
                    acc1 = _mm256_fmadd_ps(f2, x1_2, acc1);
                    acc1 = _mm256_fmadd_ps(f3, x1_3, acc1);
                    *t1_ptrs[k] = _mm256_fmadd_ps(vd, acc1, *t1_ptrs[k]);
                }
            }
        }
        f32* o0 = out_base + t0 * out_stride;
        o0[0] = hsum_ps(tot00); o0[1] = hsum_ps(tot10); o0[2] = hsum_ps(tot20); o0[3] = hsum_ps(tot30);
        if (nt == 2) {
            f32* o1 = out_base + (t0 + 1) * out_stride;
            o1[0] = hsum_ps(tot01); o1[1] = hsum_ps(tot11); o1[2] = hsum_ps(tot21); o1[3] = hsum_ps(tot31);
        }
    }
}

// Register-blocked Q4_K x Q8_K microkernel: R weight rows x MT tokens (R in {4, 8, 16}, MT in {2, 3, 4}).
// Uses zero-spill 2-row x MT-token inner passes over j=0..3 so all 2*MT <= 8 __m256i accumulators
// stay pinned in ymm0..ymm7 while decoded Q4_K nibbles/scales/mins are reused across all MT tokens.
template <u64 R, u64 MT>
inline void vec_dot_q4_k_q8_k_tile_avx2(
    const u8* w_base,
    u64 row_bytes,
    const u8* q8k_tile,
    u64 q8k_row_bytes,
    u64 cols,
    f32* out_base,
    u64 out_stride,
    PrefetchPolicy prefetch) noexcept {
    static_assert(R % 2 == 0 && R >= 2 && R <= 16, "R must be even in [2,16]");
    static_assert(MT >= 2 && MT <= 4, "MT must be in [2,4]");

    const u64 nb = cols / kQK_K;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    const BlockQ4_K* w_rows[R]{};
    for (u64 r = 0; r < R; ++r) {
        w_rows[r] = reinterpret_cast<const BlockQ4_K*>(w_base + r * row_bytes);
    }

    f32 sums[R][MT]{};

    for (u64 b = 0; b < nb; ++b) {
        if (prefetch != PrefetchPolicy::None) {
            for (u64 r = 0; r < R; ++r) {
                prefetch_q4k_block(w_rows[r], b, nb, prefetch);
            }
        }

        const QuantizedQ8KBlock* ybs[MT]{};
        __m256i bsum_pairs32[MT]{};
        f32 d_y[MT]{};
        for (u64 t = 0; t < MT; ++t) {
            ybs[t] = reinterpret_cast<const QuantizedQ8KBlock*>(q8k_tile + t * q8k_row_bytes) + b;
            d_y[t] = ybs[t]->d;
            const __m256i bsums16 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(ybs[t]->bsums));
            bsum_pairs32[t] = _mm256_madd_epi16(bsums16, ones16);
        }

        for (u64 r0 = 0; r0 < R; r0 += 2) {
            const BlockQ4_K& xb0 = w_rows[r0 + 0][b];
            const BlockQ4_K& xb1 = w_rows[r0 + 1][b];

            i32 sc0[8]{}, m0[8]{};
            i32 sc1[8]{}, m1[8]{};
            unpack_q4_k_scales(xb0.scales, sc0, m0);
            unpack_q4_k_scales(xb1.scales, sc1, m1);

            __m256i acc0[MT];
            __m256i acc1[MT];
            for (u64 t = 0; t < MT; ++t) {
                acc0[t] = _mm256_setzero_si256();
                acc1[t] = _mm256_setzero_si256();
            }

            for (u32 j = 0; j < 4; ++j) {
                const u32 is = j * 2;
                const __m256i qb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb0.qs + j * 32));
                const __m256i qb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb1.qs + j * 32));
                const __m256i q0_lo = _mm256_and_si256(qb0, mask_lo);
                const __m256i q1_lo = _mm256_and_si256(qb1, mask_lo);
                const __m256i q0_hi = _mm256_and_si256(_mm256_srli_epi16(qb0, 4), mask_lo);
                const __m256i q1_hi = _mm256_and_si256(_mm256_srli_epi16(qb1, 4), mask_lo);

                const __m256i vsc0_lo = _mm256_set1_epi32(sc0[is]);
                const __m256i vsc1_lo = _mm256_set1_epi32(sc1[is]);
                const __m256i vsc0_hi = _mm256_set1_epi32(sc0[is + 1]);
                const __m256i vsc1_hi = _mm256_set1_epi32(sc1[is + 1]);

                for (u64 t = 0; t < MT; ++t) {
                    const __m256i y_lo = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(ybs[t]->qs + j * 64 + 0));
                    const __m256i s0_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q0_lo, y_lo), ones16);
                    const __m256i s1_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q1_lo, y_lo), ones16);
                    acc0[t] = _mm256_add_epi32(acc0[t], _mm256_mullo_epi32(s0_lo, vsc0_lo));
                    acc1[t] = _mm256_add_epi32(acc1[t], _mm256_mullo_epi32(s1_lo, vsc1_lo));

                    const __m256i y_hi = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(ybs[t]->qs + j * 64 + 32));
                    const __m256i s0_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q0_hi, y_hi), ones16);
                    const __m256i s1_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q1_hi, y_hi), ones16);
                    acc0[t] = _mm256_add_epi32(acc0[t], _mm256_mullo_epi32(s0_hi, vsc0_hi));
                    acc1[t] = _mm256_add_epi32(acc1[t], _mm256_mullo_epi32(s1_hi, vsc1_hi));
                }
            }

            const __m256i m0_vec = _mm256_setr_epi32(
                m0[0], m0[1], m0[2], m0[3], m0[4], m0[5], m0[6], m0[7]);
            const __m256i m1_vec = _mm256_setr_epi32(
                m1[0], m1[1], m1[2], m1[3], m1[4], m1[5], m1[6], m1[7]);
            const f32 d0_w = f16_to_f32_avx(xb0.d);
            const f32 dmin0_w = f16_to_f32_avx(xb0.dmin);
            const f32 d1_w = f16_to_f32_avx(xb1.d);
            const f32 dmin1_w = f16_to_f32_avx(xb1.dmin);

            for (u64 t = 0; t < MT; ++t) {
                const i32 min0 = hsum_epi32(_mm256_mullo_epi32(bsum_pairs32[t], m0_vec));
                const i32 min1 = hsum_epi32(_mm256_mullo_epi32(bsum_pairs32[t], m1_vec));
                sums[r0 + 0][t] += d_y[t] * (d0_w * static_cast<f32>(hsum_epi32(acc0[t]))
                                           - dmin0_w * static_cast<f32>(min0));
                sums[r0 + 1][t] += d_y[t] * (d1_w * static_cast<f32>(hsum_epi32(acc1[t]))
                                           - dmin1_w * static_cast<f32>(min1));
            }
        }
    }

    for (u64 t = 0; t < MT; ++t) {
        f32* out = out_base + t * out_stride;
        for (u64 r = 0; r < R; ++r) {
            out[r] = sums[r][t];
        }
    }
}

template <u64 R>
inline void dispatch_q4_k_q8_k_tile_mt(
    const u8* w_base,
    u64 row_bytes,
    const u8* q8k_tile,
    u64 q8k_row_bytes,
    u64 cols,
    u64 mt,
    f32* out_base,
    u64 out_stride,
    PrefetchPolicy prefetch) noexcept {
    if (mt == 4) {
        vec_dot_q4_k_q8_k_tile_avx2<R, 4>(w_base, row_bytes, q8k_tile, q8k_row_bytes, cols, out_base, out_stride, prefetch);
    } else if (mt == 3) {
        vec_dot_q4_k_q8_k_tile_avx2<R, 3>(w_base, row_bytes, q8k_tile, q8k_row_bytes, cols, out_base, out_stride, prefetch);
    } else if (mt == 2) {
        vec_dot_q4_k_q8_k_tile_avx2<R, 2>(w_base, row_bytes, q8k_tile, q8k_row_bytes, cols, out_base, out_stride, prefetch);
    } else {
        for (u64 r = 0; r < R; ++r) {
            out_base[r] = vec_dot_q4_k_q8_k_avx2(w_base + r * row_bytes, q8k_tile, cols);
        }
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

// Campaign 014: Exact non-saturating Q8_0 x Q8_0 integer dot product (AVX2 maddubs + madd).
// Uses |w| in [0, 128] and sign(x, w) in [-127, 127]. Max pair magnitude = 128*127*2 = 32512 <= 32767.
inline void vec_dot_q8_0_q8_0_4rows_m_tokens_avx2(
    const u8* w_base,
    u64 row_bytes,
    const u8* x_q80_base,
    u64 x_row_bytes,
    u64 cols,
    u64 mt,
    f32* out_base,
    u64 out_stride) noexcept {
    const u64 nb = cols / kQK8_0;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const BlockQ8_0* r0 = reinterpret_cast<const BlockQ8_0*>(w_base + 0 * row_bytes);
    const BlockQ8_0* r1 = reinterpret_cast<const BlockQ8_0*>(w_base + 1 * row_bytes);
    const BlockQ8_0* r2 = reinterpret_cast<const BlockQ8_0*>(w_base + 2 * row_bytes);
    const BlockQ8_0* r3 = reinterpret_cast<const BlockQ8_0*>(w_base + 3 * row_bytes);

    f32 sums[4][4]{};
    const BlockQ8_0* xbs[4]{};
    for (u64 t = 0; t < mt; ++t) {
        xbs[t] = reinterpret_cast<const BlockQ8_0*>(x_q80_base + t * x_row_bytes);
    }

    for (u64 b = 0; b < nb; ++b) {
        if (b + 4 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + b + 4), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + b + 4), _MM_HINT_T0);
        }
        const BlockQ8_0* w_blks[4] = {&r0[b], &r1[b], &r2[b], &r3[b]};
        f32 dw[4]{
            f16_to_f32_avx(w_blks[0]->d),
            f16_to_f32_avx(w_blks[1]->d),
            f16_to_f32_avx(w_blks[2]->d),
            f16_to_f32_avx(w_blks[3]->d)
        };
        __m256i qw[4]{
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_blks[0]->qs)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_blks[1]->qs)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_blks[2]->qs)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_blks[3]->qs))
        };
        __m256i aw[4]{
            _mm256_sign_epi8(qw[0], qw[0]),
            _mm256_sign_epi8(qw[1], qw[1]),
            _mm256_sign_epi8(qw[2], qw[2]),
            _mm256_sign_epi8(qw[3], qw[3])
        };

        for (u64 t = 0; t < mt; ++t) {
            const BlockQ8_0& xb = xbs[t][b];
            const f32 dx = f16_to_f32_avx(xb.d);
            const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
            for (u32 k = 0; k < 4; ++k) {
                const __m256i sx = _mm256_sign_epi8(qx, qw[k]);
                const __m256i p16 = _mm256_maddubs_epi16(aw[k], sx);
                const __m256i s32 = _mm256_madd_epi16(p16, ones16);
                sums[k][t] += (dw[k] * dx) * static_cast<f32>(hsum_epi32(s32));
            }
        }
    }

    for (u64 t = 0; t < mt; ++t) {
        f32* out = out_base + t * out_stride;
        out[0] = sums[0][t];
        out[1] = sums[1][t];
        out[2] = sums[2][t];
        out[3] = sums[3][t];
    }
}

void quantize_row_q8_0_avx2(const f32* x, void* vx_q80, u64 n) {
    auto* blocks = static_cast<BlockQ8_0*>(vx_q80);
    const u64 nb = n / kQK8_0;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (u64 b = 0; b < nb; ++b) {
        const f32* xb = x + b * kQK8_0;
        __m256 amax_v = _mm256_setzero_ps();
        const __m256 v0 = _mm256_loadu_ps(xb + 0);
        const __m256 v1 = _mm256_loadu_ps(xb + 8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);
        amax_v = _mm256_max_ps(amax_v, _mm256_andnot_ps(sign_mask, v0));
        amax_v = _mm256_max_ps(amax_v, _mm256_andnot_ps(sign_mask, v1));
        amax_v = _mm256_max_ps(amax_v, _mm256_andnot_ps(sign_mask, v2));
        amax_v = _mm256_max_ps(amax_v, _mm256_andnot_ps(sign_mask, v3));
        const f32 amax = hmax_ps(amax_v);
        const f32 d = amax / 127.0f;
        const f32 id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        blocks[b].d = fp32_to_fp16(d);
        const __m256 vid = _mm256_set1_ps(id);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));
        const __m256i p01 = _mm256_packs_epi32(i0, i1);
        const __m256i p23 = _mm256_packs_epi32(i2, i3);
        const __m256i p01_ord = _mm256_permute4x64_epi64(p01, _MM_SHUFFLE(3, 1, 2, 0));
        const __m256i p23_ord = _mm256_permute4x64_epi64(p23, _MM_SHUFFLE(3, 1, 2, 0));
        const __m128i b0 = _mm_packs_epi16(_mm256_castsi256_si128(p01_ord), _mm256_extracti128_si256(p01_ord, 1));
        const __m128i b1 = _mm_packs_epi16(_mm256_castsi256_si128(p23_ord), _mm256_extracti128_si256(p23_ord, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(blocks[b].qs + 0), b0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(blocks[b].qs + 16), b1);
    }
}

f32 vec_dot_q8_0_q8_0_avx2(const void* vx_q80, const void* vy_q80, u64 n) {
    const auto* x = static_cast<const BlockQ8_0*>(vx_q80);
    const auto* y = static_cast<const BlockQ8_0*>(vy_q80);
    const u64 nb = n / kQK8_0;
    const __m256i ones16 = _mm256_set1_epi16(1);
    f32 sum = 0.0f;
    for (u64 b = 0; b < nb; ++b) {
        const __m256i qx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs));
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        const __m256i sy = _mm256_sign_epi8(qy, qx);
        const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
        const __m256i s32 = _mm256_madd_epi16(p16, ones16);
        sum += (f16_to_f32_avx(x[b].d) * f16_to_f32_avx(y[b].d)) * static_cast<f32>(hsum_epi32(s32));
    }
    return sum;
}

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

f32 vec_dot_q2_k_q8_k_avx2(const void* vx_q2k, const void* vy_q8k, u64 n) {
    const auto* x_blocks = static_cast<const BlockQ2_K*>(vx_q2k);
    const auto* y_blocks = static_cast<const QuantizedQ8KBlock*>(vy_q8k);
    const u64 nb = n / kQK_K;
    const __m256i mask3 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);

    f32 total = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(x_blocks + b + 1), _MM_HINT_T0);
        }

        const BlockQ2_K& xb = x_blocks[b];
        const QuantizedQ8KBlock& yb = y_blocks[b];

        i32 min_sum = 0;
        for (u32 i = 0; i < 16; ++i) {
            min_sum += static_cast<i32>(xb.scales[i] >> 4) * static_cast<i32>(yb.bsums[i]);
        }

        __m256i acc = _mm256_setzero_si256();
        u32 is = 0;
        u32 y_off = 0;
        for (u32 half = 0; half < 2; ++half) {
            const u8* q = xb.qs + half * 32;
            const __m256i q32 = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
            for (int shift = 0; shift < 8; shift += 2) {
                const __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(q32, shift), mask3);
                const __m256i yv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(yb.qs + y_off));
                const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, yv), ones16);
                const i32 s0 = static_cast<i32>(xb.scales[is] & 0x0Fu);
                const i32 s1 = static_cast<i32>(xb.scales[is + 1] & 0x0Fu);
                const __m256i sv = _mm256_setr_epi32(s0, s0, s0, s0, s1, s1, s1, s1);
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(s, sv));
                is += 2;
                y_off += 32;
            }
        }

        const f32 d_w = f16_to_f32_avx(xb.d);
        const f32 dmin_w = f16_to_f32_avx(xb.dmin);
        const f32 d_y = yb.d;
        total += (d_w * d_y) * static_cast<f32>(hsum_epi32(acc))
               - (dmin_w * d_y) * static_cast<f32>(min_sum);
    }

    return total;
}

f32 vec_dot_q3_k_q8_k_avx2(const void* vx_q3k, const void* vy_q8k, u64 n) {
    const auto* x_blocks = static_cast<const BlockQ3_K*>(vx_q3k);
    const auto* y_blocks = static_cast<const QuantizedQ8KBlock*>(vy_q8k);
    const u64 nb = n / kQK_K;
    const __m256i mask3 = _mm256_set1_epi8(0x03);
    const __m256i four8 = _mm256_set1_epi8(4);
    const __m256i ones16 = _mm256_set1_epi16(1);

    f32 total = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(x_blocks + b + 1), _MM_HINT_T0);
        }

        const BlockQ3_K& xb = x_blocks[b];
        const QuantizedQ8KBlock& yb = y_blocks[b];

        i8 sc[16]{};
        unpack_q3_k_scales(xb.scales, sc);

        const __m256i hm32 = _mm256_set_m128i(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.hmask + 16)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.hmask)));

        __m256i acc = _mm256_setzero_si256();
        u32 is = 0;
        u32 y_off = 0;
        u32 bit = 1u;
        for (u32 half = 0; half < 2; ++half) {
            const u8* q = xb.qs + half * 32;
            const __m256i q32 = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
            for (int shift = 0; shift < 8; shift += 2) {
                const __m256i q_lo = _mm256_and_si256(_mm256_srli_epi16(q32, shift), mask3);
                const __m256i mvec = _mm256_set1_epi8(static_cast<char>(bit & 0xFFu));
                const __m256i has_bit = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, mvec), mvec);
                const __m256i miss4 = _mm256_andnot_si256(has_bit, four8);

                const __m256i yv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(yb.qs + y_off));
                const __m256i p_lo = _mm256_maddubs_epi16(q_lo, yv);
                const __m256i p_m4 = _mm256_maddubs_epi16(miss4, yv);
                const __m256i s = _mm256_madd_epi16(_mm256_sub_epi16(p_lo, p_m4), ones16);

                const i32 s0 = static_cast<i32>(sc[is]);
                const i32 s1 = static_cast<i32>(sc[is + 1]);
                const __m256i sv = _mm256_setr_epi32(s0, s0, s0, s0, s1, s1, s1, s1);
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(s, sv));
                bit <<= 1;
                is += 2;
                y_off += 32;
            }
        }

        const f32 d_w = f16_to_f32_avx(xb.d);
        const f32 d_y = yb.d;
        total += (d_w * d_y) * static_cast<f32>(hsum_epi32(acc));
    }

    return total;
}

f32 vec_dot_q2_k_f32_avx2(const void* vx, const f32* y, u64 n) {
    const u64 nb = n / kQK_K;
    thread_local std::vector<QuantizedQ8KBlock> tl_q8k;
    if (tl_q8k.size() < nb) {
        tl_q8k.resize(static_cast<size_t>(nb));
    }
    quantize_row_q8_k_avx2(y, tl_q8k.data(), n);
    return vec_dot_q2_k_q8_k_avx2(vx, tl_q8k.data(), n);
}

f32 vec_dot_q3_k_f32_avx2(const void* vx, const f32* y, u64 n) {
    const u64 nb = n / kQK_K;
    thread_local std::vector<QuantizedQ8KBlock> tl_q8k;
    if (tl_q8k.size() < nb) {
        tl_q8k.resize(static_cast<size_t>(nb));
    }
    quantize_row_q8_k_avx2(y, tl_q8k.data(), n);
    return vec_dot_q3_k_q8_k_avx2(vx, tl_q8k.data(), n);
}

inline void vec_dot_q2_k_q8_k_4rows_avx2(
    const u8* w_base,
    u64 row_bytes,
    const void* vy_q8k,
    u64 cols,
    f32* out4) noexcept {
    const auto* r0 = reinterpret_cast<const BlockQ2_K*>(w_base + 0 * row_bytes);
    const auto* r1 = reinterpret_cast<const BlockQ2_K*>(w_base + 1 * row_bytes);
    const auto* r2 = reinterpret_cast<const BlockQ2_K*>(w_base + 2 * row_bytes);
    const auto* r3 = reinterpret_cast<const BlockQ2_K*>(w_base + 3 * row_bytes);
    const auto* y_blocks = static_cast<const QuantizedQ8KBlock*>(vy_q8k);
    const u64 nb = cols / kQK_K;
    const __m256i mask3 = _mm256_set1_epi8(0x03);
    const __m256i mask15_16 = _mm256_set1_epi16(0x000F);

    f32 tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (u64 b = 0; b < nb; ++b) {
        const QuantizedQ8KBlock& yb = y_blocks[b];
        const f32 d_y = yb.d;
        const __m256i bsums16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.bsums));
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 0));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 32));
        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 64));
        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 96));
        const __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 128));
        const __m256i y5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 160));
        const __m256i y6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 192));
        const __m256i y7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 224));

        auto step_row = [&](const BlockQ2_K& xb, f32& tot) {
            const __m256i sc_u16 = _mm256_cvtepu8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.scales)));
            const __m256i mins16 = _mm256_srli_epi16(sc_u16, 4);
            const i32 min_sum = hsum_epi32(_mm256_madd_epi16(mins16, bsums16));

            const __m256i q_a = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.qs + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.qs + 0)));
            const __m256i q_b = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.qs + 48)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.qs + 32)));

            const u8* sc = xb.scales;
            auto sc_pair = [](u8 a, u8 b) noexcept -> __m256i {
                return _mm256_set_m128i(
                    _mm_set1_epi16(static_cast<i16>(b & 0x0Fu)),
                    _mm_set1_epi16(static_cast<i16>(a & 0x0Fu)));
            };
            (void)mask15_16;
            __m256i acc = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(q_a, mask3), y0), sc_pair(sc[0], sc[1]));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q_a, 2), mask3), y1), sc_pair(sc[2], sc[3])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q_a, 4), mask3), y2), sc_pair(sc[4], sc[5])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q_a, 6), mask3), y3), sc_pair(sc[6], sc[7])));

            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(q_b, mask3), y4), sc_pair(sc[8], sc[9])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q_b, 2), mask3), y5), sc_pair(sc[10], sc[11])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q_b, 4), mask3), y6), sc_pair(sc[12], sc[13])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q_b, 6), mask3), y7), sc_pair(sc[14], sc[15])));

            tot += (f16_to_f32_avx(xb.d) * d_y) * static_cast<f32>(hsum_epi32(acc))
                 - (f16_to_f32_avx(xb.dmin) * d_y) * static_cast<f32>(min_sum);
        };

        step_row(r0[b], tot0);
        step_row(r1[b], tot1);
        step_row(r2[b], tot2);
        step_row(r3[b], tot3);
    }
    out4[0] = tot0;
    out4[1] = tot1;
    out4[2] = tot2;
    out4[3] = tot3;
}

inline void vec_dot_q3_k_q8_k_4rows_avx2(
    const u8* w_base,
    u64 row_bytes,
    const void* vy_q8k,
    u64 cols,
    f32* out4) noexcept {
    const auto* r0 = reinterpret_cast<const BlockQ3_K*>(w_base + 0 * row_bytes);
    const auto* r1 = reinterpret_cast<const BlockQ3_K*>(w_base + 1 * row_bytes);
    const auto* r2 = reinterpret_cast<const BlockQ3_K*>(w_base + 2 * row_bytes);
    const auto* r3 = reinterpret_cast<const BlockQ3_K*>(w_base + 3 * row_bytes);
    const auto* y_blocks = static_cast<const QuantizedQ8KBlock*>(vy_q8k);
    const u64 nb = cols / kQK_K;
    const __m256i mask3 = _mm256_set1_epi8(0x03);
    const __m256i four8 = _mm256_set1_epi8(4);

    f32 tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (u64 b = 0; b < nb; ++b) {
        const QuantizedQ8KBlock& yb = y_blocks[b];
        const f32 d_y = yb.d;
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 0));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 32));
        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 64));
        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 96));
        const __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 128));
        const __m256i y5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 160));
        const __m256i y6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 192));
        const __m256i y7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb.qs + 224));

        auto step_row = [&](const BlockQ3_K& xb, f32& tot) {
            i8 sc[16]{};
            unpack_q3_k_scales(xb.scales, sc);
            const __m256i hm32 = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.hmask + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.hmask)));
            const __m256i q_a = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.qs + 16)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.qs + 0)));
            const __m256i q_b = _mm256_set_m128i(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.qs + 48)),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb.qs + 32)));

            auto step32 = [&](const __m256i& q_src, int shift, u32 bit, const __m256i& yv, i8 s0, i8 s1) noexcept -> __m256i {
                const __m256i q_lo = _mm256_and_si256(_mm256_srli_epi16(q_src, shift), mask3);
                const __m256i mvec = _mm256_set1_epi8(static_cast<char>(bit & 0xFFu));
                const __m256i has_bit = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, mvec), mvec);
                const __m256i miss4 = _mm256_andnot_si256(has_bit, four8);
                const __m256i p = _mm256_sub_epi16(
                    _mm256_maddubs_epi16(q_lo, yv),
                    _mm256_maddubs_epi16(miss4, yv));
                const __m256i sc16 = _mm256_set_m128i(
                    _mm_set1_epi16(static_cast<i16>(s1)),
                    _mm_set1_epi16(static_cast<i16>(s0)));
                return _mm256_madd_epi16(p, sc16);
            };

            __m256i acc = step32(q_a, 0, 1u, y0, sc[0], sc[1]);
            acc = _mm256_add_epi32(acc, step32(q_a, 2, 2u, y1, sc[2], sc[3]));
            acc = _mm256_add_epi32(acc, step32(q_a, 4, 4u, y2, sc[4], sc[5]));
            acc = _mm256_add_epi32(acc, step32(q_a, 6, 8u, y3, sc[6], sc[7]));
            acc = _mm256_add_epi32(acc, step32(q_b, 0, 16u, y4, sc[8], sc[9]));
            acc = _mm256_add_epi32(acc, step32(q_b, 2, 32u, y5, sc[10], sc[11]));
            acc = _mm256_add_epi32(acc, step32(q_b, 4, 64u, y6, sc[12], sc[13]));
            acc = _mm256_add_epi32(acc, step32(q_b, 6, 128u, y7, sc[14], sc[15]));

            tot += (f16_to_f32_avx(xb.d) * d_y) * static_cast<f32>(hsum_epi32(acc));
        };

        step_row(r0[b], tot0);
        step_row(r1[b], tot1);
        step_row(r2[b], tot2);
        step_row(r3[b], tot3);
    }
    out4[0] = tot0;
    out4[1] = tot1;
    out4[2] = tot2;
    out4[3] = tot3;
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

void sigmoid_mul_inplace_avx2(f32* out, const f32* z, u64 n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    u64 i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vz = _mm256_loadu_ps(z + i);
        const __m256 vo = _mm256_loadu_ps(out + i);
        const __m256 denom = _mm256_add_ps(one, fast_exp_ps(_mm256_sub_ps(zero, vz)));
        _mm256_storeu_ps(out + i, _mm256_div_ps(vo, denom));
    }
    for (; i < n; ++i) {
        out[i] *= 1.0f / (1.0f + std::exp(-z[i]));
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

f32 swiglu_amax_avx2(const f32* gate, const f32* up, f32* y, u64 n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    u64 i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 vg = _mm256_loadu_ps(gate + i);
        const __m256 vu = _mm256_loadu_ps(up + i);
        const __m256 neg_g = _mm256_sub_ps(zero, vg);
        const __m256 sig = _mm256_div_ps(vg, _mm256_add_ps(one, fast_exp_ps(neg_g)));
        const __m256 val = _mm256_mul_ps(sig, vu);
        _mm256_storeu_ps(y + i, val);
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(val, abs_mask));
    }
    const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    const __m128 m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    const __m128 m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
    f32 amax = _mm_cvtss_f32(m32);
    for (; i < n; ++i) {
        const f32 g = gate[i];
        const f32 val = (g / (1.0f + std::exp(-g))) * up[i];
        y[i] = val;
        const f32 aval = std::fabs(val);
        if (aval > amax) {
            amax = aval;
        }
    }
    return amax;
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

// IQ4_XS: 256-element super-blocks of eight 32-element sub-blocks, each with a 6-bit scale
// (biased by 32) and 4-bit indices into the IQ4 non-linear table (same LUT as IQ4_NL).
f32 vec_dot_iq4_xs_f32_avx2(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockIQ4_XS*>(vx);
    const u64 nb = n / kQK_K;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL.data()));
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m256 total_acc = _mm256_setzero_ps();
    for (u64 b = 0; b < nb; ++b) {
        const BlockIQ4_XS& blk = blocks[b];
        const f32 d = f16_to_f32_avx(blk.d);
        const f32* yb = y + b * kQK_K;
        for (u32 ib = 0; ib < 8; ++ib) {
            const i32 ls = static_cast<i32>(((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                                            (((blk.scales_h >> (2 * ib)) & 3u) << 4));
            const __m256 vd = _mm256_set1_ps(d * static_cast<f32>(ls - 32));
            const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + ib * 16));
            const __m128i val_lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask_lo));
            const __m128i val_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask_lo));
            const f32* ys = yb + ib * 32;
            const __m256 acc = _mm256_add_ps(dot_i8x16_ps(val_lo, ys), dot_i8x16_ps(val_hi, ys + 16));
            total_acc = _mm256_fmadd_ps(vd, acc, total_acc);
        }
    }
    return hsum_ps(total_acc);
}

// Generic path for formats without a dedicated SIMD kernel (Q5_0, Q5_1, Q5_K): decode each
// 256-element chunk with the WinInfer reference decoder, then FMA-dot with AVX2.
f32 vec_dot_dequant_f32_avx2(u32 ggml_type_id, const void* vx, const f32* y, u64 n) {
    const GGMLType type = static_cast<GGMLType>(ggml_type_id);
    const QuantTypeTraits tr = get_quant_traits(type);
    if (!tr.decode_supported || tr.block_size == 0 || (n % tr.block_size) != 0) {
        return 0.0f;
    }
    const u64 chunk_elems = (tr.block_size >= 256) ? tr.block_size : 256;
    alignas(32) f32 buf[256];
    const u8* src = static_cast<const u8*>(vx);
    f32 sum = 0.0f;
    for (u64 off = 0; off < n; off += chunk_elems) {
        const u64 cnt = (std::min)(chunk_elems, n - off);
        if (!dequantize_row_to_f32(type, src, buf, cnt).is_ok()) {
            return sum;
        }
        sum += dot_f32_avx2(buf, y + off, cnt);
        src += (cnt / tr.block_size) * tr.type_size;
    }
    return sum;
}

bool is_generic_dequant_type(u32 ggml_type_id) noexcept {
    return ggml_type_id == kGGMLTypeQ5_0 || ggml_type_id == kGGMLTypeQ5_1 || ggml_type_id == kGGMLTypeQ5_K;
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

        case kGGMLTypeQ2_K: {
            if (cols % kQK_K != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q2_K cols must be a multiple of 256");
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
                    vec_dot_q2_k_q8_k_4rows_avx2(
                        W + r0 * row_bytes, row_bytes, q8k_ptr, cols, y + r0);
                } else {
                    for (u64 r = r0; r < rows; ++r) {
                        y[r] = vec_dot_q2_k_q8_k_avx2(W + r * row_bytes, q8k_ptr, cols);
                    }
                }
            });
            return Status::ok();
        }

        case kGGMLTypeQ3_K: {
            if (cols % kQK_K != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q3_K cols must be a multiple of 256");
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
                    vec_dot_q3_k_q8_k_4rows_avx2(
                        W + r0 * row_bytes, row_bytes, q8k_ptr, cols, y + r0);
                } else {
                    for (u64 r = r0; r < rows; ++r) {
                        y[r] = vec_dot_q3_k_q8_k_avx2(W + r * row_bytes, q8k_ptr, cols);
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

        case kGGMLTypeIQ4_XS:
            if (cols % kQK_K != 0) {
                return Status::error(StatusCode::InvalidArgument, "IQ4_XS cols must be a multiple of 256");
            }
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_iq4_xs_f32_avx2(W + r * row_bytes, x, cols);
            });
            return Status::ok();

        case kGGMLTypeQ5_0:
        case kGGMLTypeQ5_1:
        case kGGMLTypeQ5_K:
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_dequant_f32_avx2(ggml_type_id, W + r * row_bytes, x, cols);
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
    return gemm_quant_avx2_ex(
        pool, ggml_type_id, W, X_batch, Y_batch, batch_m, rows, cols, GemmConfig{}, nullptr);
}

Status gemm_quant_avx2_ex(
    ThreadPool& pool,
    u32 ggml_type_id,
    const u8* W,
    const f32* X_batch,
    f32* Y_batch,
    u64 batch_m,
    u64 rows,
    u64 cols,
    const GemmConfig& cfg,
    GemmStats* stats) {
    if (batch_m == 0 || rows == 0 || cols == 0) {
        return Status::ok();
    }
    if (W == nullptr || X_batch == nullptr || Y_batch == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "gemm_quant_avx2_ex: null pointer");
    }
    if (batch_m == 1) {
        return gemv_quant_avx2(pool, ggml_type_id, W, X_batch, Y_batch, rows, cols);
    }

    const u64 row_bytes = ggml_row_bytes(ggml_type_id, cols);
    if (row_bytes == 0) {
        return Status::error(StatusCode::UnsupportedFormat, "gemm_quant_avx2_ex: unsupported ggml_type_id");
    }

    const GemmBackend backend = resolve_gemm_backend(cfg.backend);
    const PrefetchPolicy prefetch = resolve_prefetch_policy(cfg.prefetch);

    switch (ggml_type_id) {
        case kGGMLTypeF32: {
            const u32 nt = pool.num_threads();
            if (batch_m >= 32u && nt > 1u && (rows * cols * sizeof(f32)) <= 8u * 1024u * 1024u) {
                // Keep small reused F32 weights (e.g. 2 MiB MoE router) hot in L3 across threads
                // and use 3x4 register tiling (12 FMAs / 7 loads) over contiguous token tiles.
                const u32 active_t = (std::min)(8u, nt);
                const u64 m_tiles = (batch_m + 3u) / 4u;
                pool.parallel_for(0, active_t, [&](u64 tid_u64) {
                    const u64 t_beg = (m_tiles * tid_u64) / active_t;
                    const u64 t_end = (m_tiles * (tid_u64 + 1u)) / active_t;
                    for (u64 tile = t_beg; tile < t_end; ++tile) {
                        const u64 m0 = tile * 4u;
                        const u64 mt = (std::min)(u64{4}, batch_m - m0);
                        const f32* x_tile = X_batch + m0 * cols;
                        f32* y_tile = Y_batch + m0 * rows;
                        u64 r = 0;
                        for (; r + 2 < rows; r += 3) {
                            dot_f32_3rows_m_tokens_avx2(
                                reinterpret_cast<const f32*>(W + r * row_bytes),
                                reinterpret_cast<const f32*>(W + (r + 1) * row_bytes),
                                reinterpret_cast<const f32*>(W + (r + 2) * row_bytes),
                                x_tile, cols, mt,
                                y_tile + r, y_tile + r + 1, y_tile + r + 2, rows);
                        }
                        for (; r + 1 < rows; r += 2) {
                            dot_f32_2rows_m_tokens_avx2(
                                reinterpret_cast<const f32*>(W + r * row_bytes),
                                reinterpret_cast<const f32*>(W + (r + 1) * row_bytes),
                                x_tile, cols, mt,
                                y_tile + r, y_tile + r + 1, rows);
                        }
                        for (; r < rows; ++r) {
                            dot_f32_m_tokens_avx2(
                                reinterpret_cast<const f32*>(W + r * row_bytes),
                                x_tile, cols, mt, y_tile + r, rows);
                        }
                    }
                });
            } else {
                pool.parallel_for_range(0, rows, [&](u64 r_begin, u64 r_end) {
                    u64 r = r_begin;
                    for (; r + 2 < r_end; r += 3) {
                        const f32* w_row0 = reinterpret_cast<const f32*>(W + r * row_bytes);
                        const f32* w_row1 = reinterpret_cast<const f32*>(W + (r + 1) * row_bytes);
                        const f32* w_row2 = reinterpret_cast<const f32*>(W + (r + 2) * row_bytes);
                        for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                            const u64 mt = (std::min)(u64{4}, batch_m - m0);
                            dot_f32_3rows_m_tokens_avx2(
                                w_row0, w_row1, w_row2,
                                X_batch + m0 * cols, cols, mt,
                                Y_batch + m0 * rows + r,
                                Y_batch + m0 * rows + r + 1,
                                Y_batch + m0 * rows + r + 2,
                                rows);
                        }
                    }
                    for (; r + 1 < r_end; r += 2) {
                        const f32* w_row0 = reinterpret_cast<const f32*>(W + r * row_bytes);
                        const f32* w_row1 = reinterpret_cast<const f32*>(W + (r + 1) * row_bytes);
                        for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                            const u64 mt = (std::min)(u64{4}, batch_m - m0);
                            dot_f32_2rows_m_tokens_avx2(
                                w_row0,
                                w_row1,
                                X_batch + m0 * cols,
                                cols,
                                mt,
                                Y_batch + m0 * rows + r,
                                Y_batch + m0 * rows + r + 1,
                                rows);
                        }
                    }
                    for (; r < r_end; ++r) {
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
            }
            return Status::ok();
        }

        case kGGMLTypeBF16: {
            const u64 num_groups = (rows + 3) / 4;
            pool.parallel_for(0, num_groups, [&](u64 g) {
                const u64 r_begin = g * 4;
                const u64 r_end = (std::min)(rows, r_begin + 4);
                if (r_end - r_begin == 4 && backend != GemmBackend::Reference && backend != GemmBackend::Avx2) {
                    for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                        const u64 mt = (std::min)(u64{4}, batch_m - m0);
                        if (mt >= 3 && !is_singlepass_bf16_disabled()) {
                            if (mt == 3) {
                                vec_dot_bf16_2rows_mt_avx2<3>(
                                    W + (r_begin + 0) * row_bytes, row_bytes,
                                    X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 0), rows);
                                vec_dot_bf16_2rows_mt_avx2<3>(
                                    W + (r_begin + 2) * row_bytes, row_bytes,
                                    X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 2), rows);
                            } else {
                                vec_dot_bf16_2rows_mt_avx2<4>(
                                    W + (r_begin + 0) * row_bytes, row_bytes,
                                    X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 0), rows);
                                vec_dot_bf16_2rows_mt_avx2<4>(
                                    W + (r_begin + 2) * row_bytes, row_bytes,
                                    X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 2), rows);
                            }
                        } else {
                            vec_dot_bf16_4rows_m_tokens_reg_avx2(
                                W + r_begin * row_bytes,
                                row_bytes,
                                X_batch + m0 * cols,
                                cols,
                                mt,
                                Y_batch + m0 * rows + r_begin,
                                rows);
                        }
                    }
                } else {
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
                }
            });
            return Status::ok();
        }

        case kGGMLTypeQ8_0: {
            if (cols % kQK8_0 != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q8_0 cols must be a multiple of 32");
            }
            if (backend == GemmBackend::Q8_0Int) {
                const u64 x_row_bytes = (cols / kQK8_0) * sizeof(BlockQ8_0);
                const u64 total_x_bytes = batch_m * x_row_bytes;
                thread_local std::vector<u8> tl_q80_batch;
                if (tl_q80_batch.size() < total_x_bytes) {
                    tl_q80_batch.resize(static_cast<size_t>(total_x_bytes));
                }
                u8* q80_base = tl_q80_batch.data();
                if (batch_m >= 4) {
                    pool.parallel_for(0, batch_m, [&](u64 m) {
                        quantize_row_q8_0_avx2(X_batch + m * cols, q80_base + m * x_row_bytes, cols);
                    });
                } else {
                    for (u64 m = 0; m < batch_m; ++m) {
                        quantize_row_q8_0_avx2(X_batch + m * cols, q80_base + m * x_row_bytes, cols);
                    }
                }
                const u64 num_groups = (rows + 3) / 4;
                pool.parallel_for(0, num_groups, [&](u64 g) {
                    const u64 r_begin = g * 4;
                    const u64 r_end = (std::min)(rows, r_begin + 4);
                    if (r_end - r_begin == 4) {
                        for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                            const u64 mt = (std::min)(u64{4}, batch_m - m0);
                            vec_dot_q8_0_q8_0_4rows_m_tokens_avx2(
                                W + r_begin * row_bytes, row_bytes,
                                q80_base + m0 * x_row_bytes, x_row_bytes,
                                cols, mt, Y_batch + m0 * rows + r_begin, rows);
                        }
                    } else {
                        for (u64 r = r_begin; r < r_end; ++r) {
                            for (u64 m = 0; m < batch_m; ++m) {
                                Y_batch[m * rows + r] = vec_dot_q8_0_q8_0_avx2(
                                    W + r * row_bytes, q80_base + m * x_row_bytes, cols);
                            }
                        }
                    }
                });
                return Status::ok();
            }
            const u64 num_groups = (rows + 3) / 4;
            pool.parallel_for(0, num_groups, [&](u64 g) {
                const u64 r_begin = g * 4;
                const u64 r_end = (std::min)(rows, r_begin + 4);
                if (r_end - r_begin == 4 && backend != GemmBackend::Reference && backend != GemmBackend::Avx2) {
                    for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                        const u64 mt = (std::min)(u64{4}, batch_m - m0);
                        if (mt >= 3 && !is_singlepass_q8_0_disabled()) {
                            if (mt == 3) {
                                if (is_q8_0_lowspill_enabled()) {
                                    vec_dot_q8_0_2rows_mt_lowspill_avx2<3>(
                                        W + (r_begin + 0) * row_bytes, row_bytes,
                                        X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 0), rows);
                                    vec_dot_q8_0_2rows_mt_lowspill_avx2<3>(
                                        W + (r_begin + 2) * row_bytes, row_bytes,
                                        X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 2), rows);
                                } else {
                                    vec_dot_q8_0_2rows_mt_avx2<3>(
                                        W + (r_begin + 0) * row_bytes, row_bytes,
                                        X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 0), rows);
                                    vec_dot_q8_0_2rows_mt_avx2<3>(
                                        W + (r_begin + 2) * row_bytes, row_bytes,
                                        X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 2), rows);
                                }
                            } else {
                                if (is_q8_0_lowspill_enabled()) {
                                    vec_dot_q8_0_2rows_mt_lowspill_avx2<4>(
                                        W + (r_begin + 0) * row_bytes, row_bytes,
                                        X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 0), rows);
                                    vec_dot_q8_0_2rows_mt_lowspill_avx2<4>(
                                        W + (r_begin + 2) * row_bytes, row_bytes,
                                        X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 2), rows);
                                } else {
                                    vec_dot_q8_0_2rows_mt_avx2<4>(
                                        W + (r_begin + 0) * row_bytes, row_bytes,
                                        X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 0), rows);
                                    vec_dot_q8_0_2rows_mt_avx2<4>(
                                        W + (r_begin + 2) * row_bytes, row_bytes,
                                        X_batch + m0 * cols, cols, Y_batch + m0 * rows + (r_begin + 2), rows);
                                }
                            }
                        } else {
                            vec_dot_q8_0_4rows_m_tokens_avx2(
                                W + r_begin * row_bytes,
                                row_bytes,
                                X_batch + m0 * cols,
                                cols,
                                mt,
                                Y_batch + m0 * rows + r_begin,
                                rows);
                        }
                    }
                } else {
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
                }
            });
            return Status::ok();
        }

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
            const bool collect = (stats != nullptr && cfg.stats_enabled);
            if (collect) {
                stats->q4k_calls += 1;
                stats->q4k_weight_bytes += rows * row_bytes;
            }

            if (backend == GemmBackend::Reference) {
                const auto t0 = collect ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                pool.parallel_for_range(0, rows, [&](u64 r_begin, u64 r_end) {
                    for (u64 r = r_begin; r < r_end; ++r) {
                        const BlockQ4_K* w_blocks = reinterpret_cast<const BlockQ4_K*>(W + r * row_bytes);
                        for (u64 m = 0; m < batch_m; ++m) {
                            Y_batch[m * rows + r] = vec_dot_q4_k_f32_scalar_ref(
                                w_blocks, X_batch + m * cols, cols);
                        }
                    }
                });
                if (collect) {
                    stats->q4k_kernel_ns += static_cast<u64>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0).count());
                }
                return Status::ok();
            }

            const u64 q8k_row_bytes = q8_k_buffer_bytes(cols);
            const u64 total_q8k_bytes = batch_m * q8k_row_bytes;
            if (collect) {
                stats->q8k_bytes += total_q8k_bytes;
            }
            thread_local std::vector<u8> tl_q8k_batch;
            if (tl_q8k_batch.size() < total_q8k_bytes) {
                tl_q8k_batch.resize(static_cast<size_t>(total_q8k_bytes));
            }
            u8* q8k_base = tl_q8k_batch.data();

            const auto t_q0 = collect ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (batch_m >= 4) {
                pool.parallel_for(0, batch_m, [&](u64 m) {
                    quantize_row_q8_k_avx2(X_batch + m * cols, q8k_base + m * q8k_row_bytes, cols);
                });
            } else {
                for (u64 m = 0; m < batch_m; ++m) {
                    quantize_row_q8_k_avx2(X_batch + m * cols, q8k_base + m * q8k_row_bytes, cols);
                }
            }
            const auto t_k0 = collect ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (collect) {
                stats->q8k_quant_ns += static_cast<u64>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t_k0 - t_q0).count());
            }

            if (backend == GemmBackend::Avx2 || rows < 4) {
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
            } else {
                if (collect) {
                    stats->tiled_calls += 1;
                }
                // Align worker row-group boundaries to 16 floats (64B) to avoid Y_batch false sharing.
                const u64 group_rows = (rows >= 16) ? u64{16} : u64{4};
                const u64 num_groups = (rows + group_rows - 1) / group_rows;
                pool.parallel_for(0, num_groups, [&](u64 g) {
                    const u64 r_begin = g * group_rows;
                    const u64 r_end = (std::min)(rows, r_begin + group_rows);
                    u64 r = r_begin;

                    if (backend == GemmBackend::Tiled4x16) {
                        for (; r + 16 <= r_end; r += 16) {
                            const u8* w_ptr = W + r * row_bytes;
                            for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                                const u64 mt = (std::min)(u64{4}, batch_m - m0);
                                dispatch_q4_k_q8_k_tile_mt<16>(
                                    w_ptr, row_bytes, q8k_base + m0 * q8k_row_bytes, q8k_row_bytes,
                                    cols, mt, Y_batch + m0 * rows + r, rows, prefetch);
                            }
                        }
                    }
                    if (backend == GemmBackend::Tiled4x8 || backend == GemmBackend::Tiled4x16) {
                        for (; r + 8 <= r_end; r += 8) {
                            const u8* w_ptr = W + r * row_bytes;
                            for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                                const u64 mt = (std::min)(u64{4}, batch_m - m0);
                                dispatch_q4_k_q8_k_tile_mt<8>(
                                    w_ptr, row_bytes, q8k_base + m0 * q8k_row_bytes, q8k_row_bytes,
                                    cols, mt, Y_batch + m0 * rows + r, rows, prefetch);
                            }
                        }
                    }
                    for (; r + 4 <= r_end; r += 4) {
                        const u8* w_ptr = W + r * row_bytes;
                        for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                            const u64 mt = (std::min)(u64{4}, batch_m - m0);
                            dispatch_q4_k_q8_k_tile_mt<4>(
                                w_ptr, row_bytes, q8k_base + m0 * q8k_row_bytes, q8k_row_bytes,
                                cols, mt, Y_batch + m0 * rows + r, rows, prefetch);
                        }
                    }
                    for (; r < r_end; ++r) {
                        const u8* w_bytes = W + r * row_bytes;
                        const BlockQ4_K* w_blocks = reinterpret_cast<const BlockQ4_K*>(w_bytes);
                        for (u64 m0 = 0; m0 < batch_m; m0 += 4) {
                            const u64 mt = (std::min)(u64{4}, batch_m - m0);
                            const u8* q8k_tile = q8k_base + m0 * q8k_row_bytes;
                            if (mt == 1) {
                                Y_batch[m0 * rows + r] = vec_dot_q4_k_q8_k_avx2(w_bytes, q8k_tile, cols);
                            } else {
                                vec_dot_q4_k_q8_k_m_tokens_avx2(
                                    w_blocks, q8k_tile, q8k_row_bytes, cols, mt,
                                    Y_batch + m0 * rows + r, rows);
                            }
                        }
                    }
                });
            }

            if (collect) {
                stats->q4k_kernel_ns += static_cast<u64>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t_k0).count());
            }
            return Status::ok();
        }

        case kGGMLTypeF16:
        case kGGMLTypeQ2_K:
        case kGGMLTypeQ3_K:
        case kGGMLTypeQ6_K:
        case kGGMLTypeIQ4_NL:
        case kGGMLTypeIQ4_XS:
        case kGGMLTypeQ5_0:
        case kGGMLTypeQ5_1:
        case kGGMLTypeQ5_K:
            for (u64 m = 0; m < batch_m; ++m) {
                const Status st = gemv_quant_avx2(
                    pool, ggml_type_id, W, X_batch + m * cols, Y_batch + m * rows, rows, cols);
                if (!st.is_ok()) return st;
            }
            return Status::ok();

        default:
            return Status::error(StatusCode::UnsupportedFormat, "gemm_quant_avx2_ex: unsupported ggml_type_id");
    }
}

}  // namespace wininfer::cpu
