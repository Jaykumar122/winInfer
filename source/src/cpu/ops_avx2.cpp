// Owner: Agent C (CPU TurboCore)

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/quant_types.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>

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

inline f32 f16_to_f32_avx(u16 h) noexcept {
    const __m128i v = _mm_cvtsi32_si128(static_cast<i32>(h));
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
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

}  // namespace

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

void gemv_f32_avx2(const f32* W, const f32* x, f32* y, u64 rows, u64 cols) {
    for (u64 r = 0; r < rows; ++r) {
        y[r] = dot_f32_avx2(W + r * cols, x, cols);
    }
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

        u8 sc[8]{};
        u8 m[8]{};
        for (u32 j = 0; j < 4; ++j) {
            sc[j] = blk.scales[j] & 63u;
            m[j]  = blk.scales[j + 4] & 63u;
        }
        for (u32 j = 4; j < 8; ++j) {
            sc[j] = static_cast<u8>((blk.scales[j + 4] & 0x0Fu) | ((blk.scales[j - 4] >> 6) << 4));
            m[j]  = static_cast<u8>((blk.scales[j + 4] >> 4)    | ((blk.scales[j]     >> 6) << 4));
        }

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
        case kGGMLTypeF32:
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = dot_f32_avx2(reinterpret_cast<const f32*>(W + r * row_bytes), x, cols);
            });
            return Status::ok();

        case kGGMLTypeF16:
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_f16_f32_avx2(W + r * row_bytes, x, cols);
            });
            return Status::ok();

        case kGGMLTypeBF16:
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_bf16_f32_avx2(W + r * row_bytes, x, cols);
            });
            return Status::ok();

        case kGGMLTypeQ8_0:
            if (cols % kQK8_0 != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q8_0 cols must be a multiple of 32");
            }
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_q8_0_f32_avx2(W + r * row_bytes, x, cols);
            });
            return Status::ok();

        case kGGMLTypeQ4_K:
            if (cols % kQK_K != 0) {
                return Status::error(StatusCode::InvalidArgument, "Q4_K cols must be a multiple of 256");
            }
            pool.parallel_for(0, rows, [&](u64 r) {
                y[r] = vec_dot_q4_k_f32_avx2(W + r * row_bytes, x, cols);
            });
            return Status::ok();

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

}  // namespace wininfer::cpu
