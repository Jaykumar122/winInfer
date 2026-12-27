// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/moe/moe_router.hpp"

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cpu/quant_types.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace wininfer::moe {

namespace {

// Campaign 052 opt-in expert popularity histogram (zero overhead when env unset)
void record_expert_hist_c052(u32 layer, u32 num_exp, const u32* sel, u32 count) noexcept {
    static const char* const kHistPath = std::getenv("WININFER_LOG_EXPERT_HIST");
    if (kHistPath == nullptr || kHistPath[0] == '\0') {
        return;
    }
    struct ExpertHistLogger {
        std::string path;
        std::vector<std::vector<u64>> counts;
        std::mutex mtx;
        explicit ExpertHistLogger(const char* p) : path(p) {}
        ~ExpertHistLogger() {
            FILE* fp = std::fopen(path.c_str(), "w");
            if (!fp) return;
            for (size_t l = 0; l < counts.size(); ++l) {
                for (size_t e = 0; e < counts[l].size(); ++e) {
                    if (counts[l][e] > 0) {
                        std::fprintf(fp, "%zu %zu %llu\n", l, e, static_cast<unsigned long long>(counts[l][e]));
                    }
                }
            }
            std::fclose(fp);
        }
        void record(u32 l, u32 n, const u32* s, u32 c) {
            std::lock_guard<std::mutex> lk(mtx);
            if (l >= counts.size()) counts.resize(l + 1u);
            if (counts[l].size() < n) counts[l].resize(n, 0ULL);
            for (u32 i = 0; i < c; ++i) {
                if (s[i] < n) ++counts[l][s[i]];
            }
        }
    };
    static ExpertHistLogger logger(kHistPath);
    logger.record(layer, num_exp, sel, count);
}

inline constexpr u32 kTypeQ4_0 = 2;
inline constexpr u64 kQK4_0 = 32;

struct LocalBlockQ4_0 {
    u16 d;
    u8 qs[16];
};
static_assert(sizeof(LocalBlockQ4_0) == 18, "LocalBlockQ4_0 must be 18 bytes");

inline u64 moe_ggml_row_bytes(u32 ggml_type_id, u64 cols) noexcept {
    if (ggml_type_id == kTypeQ4_0) {
        return (cols % kQK4_0 == 0) ? ((cols / kQK4_0) * sizeof(LocalBlockQ4_0)) : 0;
    }
    return cpu::ggml_row_bytes(ggml_type_id, cols);
}

inline f32 silu_scalar(f32 x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline f32 hsum_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

inline i32 hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

inline f32 dot_f32_avx2_local(const f32* a, const f32* b, u64 n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    u64 i = 0;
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

inline f32 dot_f16_f32_avx2_local(const u8* vx, const f32* y, u64 n) noexcept {
    const auto* x = reinterpret_cast<const u16*>(vx);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    u64 i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 0));
        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i + 8));
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), _mm256_loadu_ps(y + i + 0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtph_ps(h1), _mm256_loadu_ps(y + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        acc0 = _mm256_fmadd_ps(_mm256_cvtph_ps(h0), _mm256_loadu_ps(y + i), acc0);
    }
    f32 sum = hsum_ps(acc0);
    for (; i < n; ++i) {
        sum += cpu::fp16_to_fp32(x[i]) * y[i];
    }
    return sum;
}

// Campaign 034: Single-pass 2-row x MT-token Q8_0 x F32 dot product (MT in 1..4).
// Reads each Q8_0 weight block ONCE across all MT tokens (eliminates the 2x weight
// read in ops_avx2.cpp vec_dot_q8_0_4rows_m_tokens_avx2 when MT=3) while keeping
// <= 8 accumulator YMMs for zero register spills on Zen 2.
template <u32 MT>
inline void dot_q8_0_2rows_mt_avx2(
    const u8* w_row0,
    const u8* w_row1,
    const f32* x_batch,
    u64 cols,
    f32* out_row0,
    f32* out_row1) noexcept {
    static_assert(MT >= 1 && MT <= 4, "MT must be in [1,4]");
    const u64 nb = cols / 32u;
    const auto* r0 = reinterpret_cast<const cpu::BlockQ8_0*>(w_row0);
    const auto* r1 = reinterpret_cast<const cpu::BlockQ8_0*>(w_row1);

    __m256 tot0[MT];
    __m256 tot1[MT];
    for (u32 m = 0; m < MT; ++m) {
        tot0[m] = _mm256_setzero_ps();
        tot1[m] = _mm256_setzero_ps();
    }

    for (u64 b = 0; b < nb; ++b) {
        if (b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(r0 + b + 4u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + b + 4u), _MM_HINT_T0);
        }
        const u64 off = b * 32u;

        // Decode row 0 once
        const __m256 vd0 = _mm256_set1_ps(cpu::fp16_to_fp32(r0[b].d));
        const __m128i q0_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 0));
        const __m128i q0_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0[b].qs + 16));
        const __m256 f0_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_lo));
        const __m256 f0_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_lo, 8)));
        const __m256 f0_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_hi));
        const __m256 f0_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_hi, 8)));

        // Decode row 1 once
        const __m256 vd1 = _mm256_set1_ps(cpu::fp16_to_fp32(r1[b].d));
        const __m128i q1_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 0));
        const __m128i q1_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1[b].qs + 16));
        const __m256 f1_0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_lo));
        const __m256 f1_1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_lo, 8)));
        const __m256 f1_2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_hi));
        const __m256 f1_3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1_hi, 8)));

        for (u32 m = 0; m < MT; ++m) {
            const f32* xm = x_batch + static_cast<u64>(m) * cols + off;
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

    for (u32 m = 0; m < MT; ++m) {
        out_row0[m] = hsum_ps(tot0[m]);
        out_row1[m] = hsum_ps(tot1[m]);
    }
}

inline void dispatch_q8_0_2rows_mt_avx2(
    const u8* w_row0,
    const u8* w_row1,
    const f32* x_batch,
    u64 cols,
    u32 mt,
    f32* out_row0,
    f32* out_row1) noexcept {
    switch (mt) {
        case 1: dot_q8_0_2rows_mt_avx2<1>(w_row0, w_row1, x_batch, cols, out_row0, out_row1); break;
        case 2: dot_q8_0_2rows_mt_avx2<2>(w_row0, w_row1, x_batch, cols, out_row0, out_row1); break;
        case 3: dot_q8_0_2rows_mt_avx2<3>(w_row0, w_row1, x_batch, cols, out_row0, out_row1); break;
        case 4: dot_q8_0_2rows_mt_avx2<4>(w_row0, w_row1, x_batch, cols, out_row0, out_row1); break;
        default: break;
    }
}

inline bool is_fused_shared_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_FUSED_SHARED");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

inline f32 dot_bf16_f32_avx2_local(const u8* vx, const f32* y, u64 n) noexcept {
    const auto* x = reinterpret_cast<const u16*>(vx);
    __m256 acc0 = _mm256_setzero_ps();
    u64 i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + i));
        const __m256i u32v = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16);
        acc0 = _mm256_fmadd_ps(_mm256_castsi256_ps(u32v), _mm256_loadu_ps(y + i), acc0);
    }
    f32 sum = hsum_ps(acc0);
    for (; i < n; ++i) {
        sum += cpu::bf16_to_fp32(x[i]) * y[i];
    }
    return sum;
}

inline f32 dot_q4_0_f32_avx2_local(const u8* vx, const f32* y, u64 n) noexcept {
    const auto* x = reinterpret_cast<const LocalBlockQ4_0*>(vx);
    const u64 nb = n / kQK4_0;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i offset8 = _mm256_set1_epi32(8);
    __m256 acc = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&x[b + 2]), _MM_HINT_T0);
        }
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].qs));
        const __m128i lo_u8 = _mm_and_si128(packed, mask_lo);
        const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);

        const __m256 q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_u8), offset8));
        const __m256 q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo_u8, 8)), offset8));
        const __m256 q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_u8), offset8));
        const __m256 q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi_u8, 8)), offset8));

        const f32* yb = y + b * kQK4_0;
        __m256 local = _mm256_mul_ps(q0, _mm256_loadu_ps(yb + 0));
        local = _mm256_fmadd_ps(q1, _mm256_loadu_ps(yb + 8), local);
        local = _mm256_fmadd_ps(q2, _mm256_loadu_ps(yb + 16), local);
        local = _mm256_fmadd_ps(q3, _mm256_loadu_ps(yb + 24), local);

        const __m256 d = _mm256_set1_ps(cpu::fp16_to_fp32(x[b].d));
        acc = _mm256_fmadd_ps(local, d, acc);
    }

    return hsum_ps(acc);
}

inline f32 dot_quant_row_avx2(u32 ggml_type_id, const u8* row_ptr, const f32* x, u64 cols) noexcept {
    switch (ggml_type_id) {
        case cpu::kGGMLTypeF32:
            return dot_f32_avx2_local(reinterpret_cast<const f32*>(row_ptr), x, cols);
        case cpu::kGGMLTypeF16:
            return dot_f16_f32_avx2_local(row_ptr, x, cols);
        case cpu::kGGMLTypeBF16:
            return dot_bf16_f32_avx2_local(row_ptr, x, cols);
        case kTypeQ4_0:
            return dot_q4_0_f32_avx2_local(row_ptr, x, cols);
        case cpu::kGGMLTypeQ8_0:
            return cpu::vec_dot_q8_0_f32_avx2(row_ptr, x, cols);
        case cpu::kGGMLTypeQ2_K:
            return cpu::vec_dot_q2_k_f32_avx2(row_ptr, x, cols);
        case cpu::kGGMLTypeQ3_K:
            return cpu::vec_dot_q3_k_f32_avx2(row_ptr, x, cols);
        case cpu::kGGMLTypeQ4_K:
            return cpu::vec_dot_q4_k_f32_avx2(row_ptr, x, cols);
        case cpu::kGGMLTypeQ6_K:
            return cpu::vec_dot_q6_k_f32_avx2(row_ptr, x, cols);
        case cpu::kGGMLTypeIQ4_NL:
            return cpu::vec_dot_iq4_nl_f32_avx2(row_ptr, x, cols);
        case cpu::kGGMLTypeIQ4_XS:
            return cpu::vec_dot_iq4_xs_f32_avx2(row_ptr, x, cols);
        case cpu::kGGMLTypeQ5_0:
        case cpu::kGGMLTypeQ5_1:
        case cpu::kGGMLTypeQ5_K:
            return cpu::vec_dot_dequant_f32_avx2(ggml_type_id, row_ptr, x, cols);
        default:
            return 0.0f;
    }
}

void dot_q8_0_f32_4rows_local(
    const u8* r0,
    const u8* r1,
    const u8* r2,
    const u8* r3,
    const f32* y,
    u64 n,
    f32& out0,
    f32& out1,
    f32& out2,
    f32& out3) noexcept {
    const auto* x0 = reinterpret_cast<const cpu::BlockQ8_0*>(r0);
    const auto* x1 = reinterpret_cast<const cpu::BlockQ8_0*>(r1);
    const auto* x2 = reinterpret_cast<const cpu::BlockQ8_0*>(r2);
    const auto* x3 = reinterpret_cast<const cpu::BlockQ8_0*>(r3);
    const u64 nb = n / cpu::kQK8_0;

    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&x0[b + 2]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&x1[b + 2]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&x2[b + 2]), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(&x3[b + 2]), _MM_HINT_T0);
        }

        const f32* yb = y + b * cpu::kQK8_0;
        const __m256 y0 = _mm256_loadu_ps(yb + 0);
        const __m256 y1 = _mm256_loadu_ps(yb + 8);
        const __m256 y2 = _mm256_loadu_ps(yb + 16);
        const __m256 y3 = _mm256_loadu_ps(yb + 24);

        auto accum_row = [&](const cpu::BlockQ8_0& blk, __m256& acc) {
            const __m256 d = _mm256_set1_ps(cpu::fp16_to_fp32(blk.d));
            const __m128i q_lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m128i q_hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16));
            __m256 local = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_lo)), y0);
            local = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_lo, 8))), y1, local);
            local = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_hi)), y2, local);
            local = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_hi, 8))), y3, local);
            acc = _mm256_fmadd_ps(local, d, acc);
        };

        accum_row(x0[b], sum0);
        accum_row(x1[b], sum1);
        accum_row(x2[b], sum2);
        accum_row(x3[b], sum3);
    }

    out0 = hsum_ps(sum0);
    out1 = hsum_ps(sum1);
    out2 = hsum_ps(sum2);
    out3 = hsum_ps(sum3);
}

inline bool is_moe_c043_simd_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_MOE_C043_SIMD");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

inline bool is_moe_split_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_ENABLE_MOE_SPLIT");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

inline bool is_moe_split_exact_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_MOE_SPLIT_EXACT");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

inline bool moe_profile_c069_enabled() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("WININFER_PROFILE_MOE_C069");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

struct MoeProfC069 {
    u64 layers = 0;
    f64 launch_ms = 0, finish_ms = 0, outgate_ms = 0, reduce_ms = 0;
    f64 b1_ms = 0, b2_ms = 0, multi_b1_ms = 0;
    u64 uni_experts = 0, multi_experts = 0;
};
inline MoeProfC069& moe_prof_state() noexcept {
    static MoeProfC069 s;
    return s;
}

inline bool is_shared_c046_opt_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_SHARED_C046_OPT");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

void quantize_row_q8k(const f32* x, LocalBlockQ8K* out_blocks, u64 n) noexcept {
    if (!is_moe_c043_simd_disabled()) {
        const u64 nb = n / cpu::kQK_K;
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256 min_val = _mm256_set1_ps(-127.0f);
        const __m256 max_val = _mm256_set1_ps(127.0f);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        const __m256i ones_u8 = _mm256_set1_epi8(1);
        const __m256i ones_i16 = _mm256_set1_epi16(1);

        for (u64 b = 0; b < nb; ++b) {
            const f32* xb = x + b * cpu::kQK_K;
            LocalBlockQ8K& blk = out_blocks[b];

            __m256 vmax0 = _mm256_setzero_ps();
            __m256 vmax1 = _mm256_setzero_ps();
            __m256 vmax2 = _mm256_setzero_ps();
            __m256 vmax3 = _mm256_setzero_ps();
            for (u64 i = 0; i < cpu::kQK_K; i += 32) {
                vmax0 = _mm256_max_ps(vmax0, _mm256_and_ps(_mm256_loadu_ps(xb + i + 0), abs_mask));
                vmax1 = _mm256_max_ps(vmax1, _mm256_and_ps(_mm256_loadu_ps(xb + i + 8), abs_mask));
                vmax2 = _mm256_max_ps(vmax2, _mm256_and_ps(_mm256_loadu_ps(xb + i + 16), abs_mask));
                vmax3 = _mm256_max_ps(vmax3, _mm256_and_ps(_mm256_loadu_ps(xb + i + 24), abs_mask));
            }
            vmax0 = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
            const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax0), _mm256_extractf128_ps(vmax0, 1));
            const __m128 m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            const __m128 m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
            const f32 amax = _mm_cvtss_f32(m32);

            if (amax <= 0.0f) {
                blk.d = 0.0f;
                std::memset(blk.qs.data(), 0, blk.qs.size());
                std::memset(blk.bsums.data(), 0, blk.bsums.size() * sizeof(i16));
                continue;
            }

            const f32 iscale = 127.0f / amax;
            blk.d = amax / 127.0f;
            const __m256 viscale = _mm256_set1_ps(iscale);

            for (u64 j = 0; j < cpu::kQK_K; j += 32) {
                const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 0), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
                const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 8), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
                const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 16), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
                const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 24), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));

                const __m256i p16_01 = _mm256_packs_epi32(i0, i1);
                const __m256i p16_23 = _mm256_packs_epi32(i2, i3);
                const __m256i p8_raw = _mm256_packs_epi16(p16_01, p16_23);
                const __m256i q8 = _mm256_permutevar8x32_epi32(p8_raw, perm);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk.qs.data() + j), q8);

                const __m256i pairs = _mm256_maddubs_epi16(ones_u8, q8);
                const __m256i quads = _mm256_madd_epi16(pairs, ones_i16);
                const __m256i s0 = _mm256_hadd_epi32(quads, quads);
                const __m256i s1 = _mm256_hadd_epi32(s0, s0);
                blk.bsums[j / 16 + 0] = static_cast<i16>(_mm256_extract_epi32(s1, 0));
                blk.bsums[j / 16 + 1] = static_cast<i16>(_mm256_extract_epi32(s1, 4));
            }
        }
        return;
    }

    const u64 nb = n / cpu::kQK_K;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 min_val = _mm256_set1_ps(-127.0f);
    const __m256 max_val = _mm256_set1_ps(127.0f);

    for (u64 b = 0; b < nb; ++b) {
        const f32* xb = x + b * cpu::kQK_K;
        LocalBlockQ8K& blk = out_blocks[b];

        __m256 vmax0 = _mm256_setzero_ps();
        __m256 vmax1 = _mm256_setzero_ps();
        for (u64 i = 0; i < cpu::kQK_K; i += 16) {
            const __m256 v0 = _mm256_and_ps(_mm256_loadu_ps(xb + i + 0), abs_mask);
            const __m256 v1 = _mm256_and_ps(_mm256_loadu_ps(xb + i + 8), abs_mask);
            vmax0 = _mm256_max_ps(vmax0, v0);
            vmax1 = _mm256_max_ps(vmax1, v1);
        }
        vmax0 = _mm256_max_ps(vmax0, vmax1);
        const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax0), _mm256_extractf128_ps(vmax0, 1));
        const __m128 m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        const __m128 m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        const f32 amax = _mm_cvtss_f32(m32);

        if (amax <= 0.0f) {
            blk.d = 0.0f;
            std::memset(blk.qs.data(), 0, blk.qs.size());
            std::memset(blk.bsums.data(), 0, blk.bsums.size() * sizeof(i16));
            continue;
        }

        const f32 iscale = 127.0f / amax;
        blk.d = amax / 127.0f;
        const __m256 viscale = _mm256_set1_ps(iscale);

        for (u64 j = 0; j < 16; ++j) {
            const f32* xj = xb + j * 16;
            const __m256 f0 = _mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xj + 0), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const __m256 f1 = _mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xj + 8), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));

            const __m256i i32_0 = _mm256_cvtps_epi32(f0);
            const __m256i i32_1 = _mm256_cvtps_epi32(f1);

            const __m128i lo0 = _mm256_castsi256_si128(i32_0);
            const __m128i hi0 = _mm256_extracti128_si256(i32_0, 1);
            const __m128i lo1 = _mm256_castsi256_si128(i32_1);
            const __m128i hi1 = _mm256_extracti128_si256(i32_1, 1);

            const __m128i p16_0 = _mm_packs_epi32(lo0, hi0);
            const __m128i p16_1 = _mm_packs_epi32(lo1, hi1);
            const __m128i p8 = _mm_packs_epi16(p16_0, p16_1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(blk.qs.data() + j * 16), p8);

            const __m128i sum16 = _mm_add_epi16(p16_0, p16_1);
            const __m128i sum8 = _mm_hadd_epi16(sum16, sum16);
            const __m128i sum4 = _mm_hadd_epi16(sum8, sum8);
            const __m128i sum2 = _mm_hadd_epi16(sum4, sum4);
            blk.bsums[j] = static_cast<i16>(_mm_extract_epi16(sum2, 0));
        }
    }
}

inline void unpack_q4k_scales(const u8* scales, u32& sc0, u32& sc1, u32& m0, u32& m1, u32 pair_idx) noexcept {
    const u32 j0 = pair_idx * 2u;
    const u32 j1 = j0 + 1u;
    if (pair_idx < 2u) {
        sc0 = scales[j0] & 63u;
        m0 = scales[j0 + 4u] & 63u;
        sc1 = scales[j1] & 63u;
        m1 = scales[j1 + 4u] & 63u;
    } else {
        sc0 = (scales[j0 + 4u] & 0x0Fu) | ((scales[j0 - 4u] >> 6) << 4);
        m0 = (scales[j0 + 4u] >> 4) | ((scales[j0] >> 6) << 4);
        sc1 = (scales[j1 + 4u] & 0x0Fu) | ((scales[j1 - 4u] >> 6) << 4);
        m1 = (scales[j1 + 4u] >> 4) | ((scales[j1] >> 6) << 4);
    }
}

// Single-row Q4_K x Q8_K dot with 1 hsum_epi32 per super-block
f32 dot_q4k_q8k_avx2(const u8* vx, const LocalBlockQ8K* y, u64 n) noexcept {
    const auto* x = reinterpret_cast<const cpu::BlockQ4_K*>(vx);
    const u64 nb = n / cpu::kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    f32 sumf = 0.0f;
    for (u64 b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&x[b + 1]), _MM_HINT_T0);
        }
        const f32 d = cpu::fp16_to_fp32(x[b].d) * y[b].d;
        const f32 dmin = cpu::fp16_to_fp32(x[b].dmin) * y[b].d;

        __m256i acc_sc = _mm256_setzero_si256();
        i32 sum_m = 0;

        for (u32 g = 0; g < 4; ++g) {
            u32 sc0 = 0, sc1 = 0, m0 = 0, m1 = 0;
            unpack_q4k_scales(x[b].scales, sc0, sc1, m0, m1, g);

            const __m256i q4_packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs + g * 32u));
            const __m256i q4_lo = _mm256_and_si256(q4_packed, low_mask);
            const __m256i q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_packed, 4), low_mask);

            const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + g * 64u));
            const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + g * 64u + 32u));

            const __m256i sum32_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo, q8_lo), ones16);
            const __m256i sum32_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi, q8_hi), ones16);

            acc_sc = _mm256_add_epi32(acc_sc, _mm256_mullo_epi32(sum32_lo, _mm256_set1_epi32(static_cast<i32>(sc0))));
            acc_sc = _mm256_add_epi32(acc_sc, _mm256_mullo_epi32(sum32_hi, _mm256_set1_epi32(static_cast<i32>(sc1))));

            const i32 bsum_lo = static_cast<i32>(y[b].bsums[g * 4u + 0u]) + static_cast<i32>(y[b].bsums[g * 4u + 1u]);
            const i32 bsum_hi = static_cast<i32>(y[b].bsums[g * 4u + 2u]) + static_cast<i32>(y[b].bsums[g * 4u + 3u]);
            sum_m += static_cast<i32>(m0) * bsum_lo + static_cast<i32>(m1) * bsum_hi;
        }

        const i32 sum_sc = hsum_epi32(acc_sc);
        sumf += d * static_cast<f32>(sum_sc) - dmin * static_cast<f32>(sum_m);
    }
    return sumf;
}

inline bool is_moe_kernel_opt_disabled() noexcept {
    static const bool disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_MOE_KERNEL_OPT");
        return v != nullptr && v[0] == '1';
    }();
    return disabled;
}

// 4-row tiled Q4_K x Q8_K dot: shares Q8_K activation loads across 4 consecutive rows
// and performs only 1 hsum_epi32 per row per super-block.
void dot_q4k_q8k_4rows_avx2_ref(
    const u8* r0,
    const u8* r1,
    const u8* r2,
    const u8* r3,
    const LocalBlockQ8K* y,
    u64 n,
    f32& out0,
    f32& out1,
    f32& out2,
    f32& out3) noexcept {
    const auto* x0 = reinterpret_cast<const cpu::BlockQ4_K*>(r0);
    const auto* x1 = reinterpret_cast<const cpu::BlockQ4_K*>(r1);
    const auto* x2 = reinterpret_cast<const cpu::BlockQ4_K*>(r2);
    const auto* x3 = reinterpret_cast<const cpu::BlockQ4_K*>(r3);
    const u64 nb = n / cpu::kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    f32 sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        // Campaign 030: Randomized 20-trial DRAM-cold sweep on Zen 2 showed b+0 (no inner SW prefetch)
        // is +26.9% faster on GateUp [2048->512] and +1.2% faster on Down [512->2048] than b+2_T0
        // (outer-loop row prefetch + Zen 2 HW stream prefetcher already saturate contiguous rows).

        const f32 yd = y[b].d;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();
        i32 sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0;

        for (u32 g = 0; g < 4; ++g) {
            const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + g * 64u));
            const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + g * 64u + 32u));
            const i32 bsum_lo = static_cast<i32>(y[b].bsums[g * 4u + 0u]) + static_cast<i32>(y[b].bsums[g * 4u + 1u]);
            const i32 bsum_hi = static_cast<i32>(y[b].bsums[g * 4u + 2u]) + static_cast<i32>(y[b].bsums[g * 4u + 3u]);

            auto step_row = [&](const cpu::BlockQ4_K& blk, __m256i& acc, i32& sm) {
                u32 sc0 = 0, sc1 = 0, m0 = 0, m1 = 0;
                unpack_q4k_scales(blk.scales, sc0, sc1, m0, m1, g);
                const __m256i q4_p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + g * 32u));
                const __m256i q4_lo = _mm256_and_si256(q4_p, low_mask);
                const __m256i q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_p, 4), low_mask);
                // Exact: maddubs produces int16 in [-3810, 3810]; sc is 6-bit [0, 63]; product fits int32 safely.
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_lo, q8_lo), _mm256_set1_epi16(static_cast<i16>(sc0))));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_hi, q8_hi), _mm256_set1_epi16(static_cast<i16>(sc1))));
                sm += static_cast<i32>(m0) * bsum_lo + static_cast<i32>(m1) * bsum_hi;
            };

            step_row(x0[b], acc0, sm0);
            step_row(x1[b], acc1, sm1);
            step_row(x2[b], acc2, sm2);
            step_row(x3[b], acc3, sm3);
        }

        sf0 += (cpu::fp16_to_fp32(x0[b].d) * yd) * static_cast<f32>(hsum_epi32(acc0)) - (cpu::fp16_to_fp32(x0[b].dmin) * yd) * static_cast<f32>(sm0);
        sf1 += (cpu::fp16_to_fp32(x1[b].d) * yd) * static_cast<f32>(hsum_epi32(acc1)) - (cpu::fp16_to_fp32(x1[b].dmin) * yd) * static_cast<f32>(sm1);
        sf2 += (cpu::fp16_to_fp32(x2[b].d) * yd) * static_cast<f32>(hsum_epi32(acc2)) - (cpu::fp16_to_fp32(x2[b].dmin) * yd) * static_cast<f32>(sm2);
        sf3 += (cpu::fp16_to_fp32(x3[b].d) * yd) * static_cast<f32>(hsum_epi32(acc3)) - (cpu::fp16_to_fp32(x3[b].dmin) * yd) * static_cast<f32>(sm3);
    }

    out0 = sf0;
    out1 = sf1;
    out2 = sf2;
    out3 = sf3;
}

// Campaign 038: Vectorized 4-row epilogue (4-way hadd_epi32 + F16C _mm_cvtph_ps)
// eliminating 4 scalar hsum_epi32 calls and 8 branchy fp16_to_fp32 calls per super-block.
void dot_q4k_q8k_4rows_avx2_opt(
    const u8* r0,
    const u8* r1,
    const u8* r2,
    const u8* r3,
    const LocalBlockQ8K* y,
    u64 n,
    f32& out0,
    f32& out1,
    f32& out2,
    f32& out3) noexcept {
    const auto* x0 = reinterpret_cast<const cpu::BlockQ4_K*>(r0);
    const auto* x1 = reinterpret_cast<const cpu::BlockQ4_K*>(r1);
    const auto* x2 = reinterpret_cast<const cpu::BlockQ4_K*>(r2);
    const auto* x3 = reinterpret_cast<const cpu::BlockQ4_K*>(r3);
    const u64 nb = n / cpu::kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    __m128 v_sf = _mm_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        const f32 yd = y[b].d;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();
        i32 sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0;

        for (u32 g = 0; g < 4; ++g) {
            const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + g * 64u));
            const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + g * 64u + 32u));
            const i32 bsum_lo = static_cast<i32>(y[b].bsums[g * 4u + 0u]) + static_cast<i32>(y[b].bsums[g * 4u + 1u]);
            const i32 bsum_hi = static_cast<i32>(y[b].bsums[g * 4u + 2u]) + static_cast<i32>(y[b].bsums[g * 4u + 3u]);

            auto step_row = [&](const cpu::BlockQ4_K& blk, __m256i& acc, i32& sm) {
                u32 sc0 = 0, sc1 = 0, m0 = 0, m1 = 0;
                unpack_q4k_scales(blk.scales, sc0, sc1, m0, m1, g);
                const __m256i q4_p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + g * 32u));
                const __m256i q4_lo = _mm256_and_si256(q4_p, low_mask);
                const __m256i q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_p, 4), low_mask);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_lo, q8_lo), _mm256_set1_epi16(static_cast<i16>(sc0))));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_hi, q8_hi), _mm256_set1_epi16(static_cast<i16>(sc1))));
                sm += static_cast<i32>(m0) * bsum_lo + static_cast<i32>(m1) * bsum_hi;
            };

            step_row(x0[b], acc0, sm0);
            step_row(x1[b], acc1, sm1);
            step_row(x2[b], acc2, sm2);
            step_row(x3[b], acc3, sm3);
        }

        const __m256i h01 = _mm256_hadd_epi32(acc0, acc1);
        const __m256i h23 = _mm256_hadd_epi32(acc2, acc3);
        const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
        const __m128i s128 = _mm_add_epi32(
            _mm256_castsi256_si128(h0123),
            _mm256_extracti128_si256(h0123, 1));
        const __m128 v_acc = _mm_cvtepi32_ps(s128);
        const __m128 v_sm = _mm_cvtepi32_ps(_mm_set_epi32(sm3, sm2, sm1, sm0));
        const __m128i d_u16 = _mm_set_epi16(0, 0, 0, 0,
            static_cast<i16>(x3[b].d), static_cast<i16>(x2[b].d),
            static_cast<i16>(x1[b].d), static_cast<i16>(x0[b].d));
        const __m128i dm_u16 = _mm_set_epi16(0, 0, 0, 0,
            static_cast<i16>(x3[b].dmin), static_cast<i16>(x2[b].dmin),
            static_cast<i16>(x1[b].dmin), static_cast<i16>(x0[b].dmin));
        const __m128 v_yd = _mm_set1_ps(yd);
        const __m128 v_d = _mm_mul_ps(_mm_cvtph_ps(d_u16), v_yd);
        const __m128 v_dm = _mm_mul_ps(_mm_cvtph_ps(dm_u16), v_yd);
        v_sf = _mm_add_ps(v_sf, _mm_sub_ps(_mm_mul_ps(v_d, v_acc), _mm_mul_ps(v_dm, v_sm)));
    }

    alignas(16) f32 res[4]{};
    _mm_store_ps(res, v_sf);
    out0 = res[0];
    out1 = res[1];
    out2 = res[2];
    out3 = res[3];
}

inline void dot_q4k_q8k_4rows_avx2(
    const u8* r0, const u8* r1, const u8* r2, const u8* r3,
    const LocalBlockQ8K* y, u64 n,
    f32& out0, f32& out1, f32& out2, f32& out3) noexcept {
    if (is_moe_kernel_opt_disabled()) {
        dot_q4k_q8k_4rows_avx2_ref(r0, r1, r2, r3, y, n, out0, out1, out2, out3);
    } else {
        dot_q4k_q8k_4rows_avx2_opt(r0, r1, r2, r3, y, n, out0, out1, out2, out3);
    }
}

// Register-blocked 2-row x m_count-token Q4_K x Q8_K dot (m_count in [1, 4]).
// Campaign 035/036 Intermediate Saturation Proof:
//   1. _mm256_maddubs_epi16(u8 q4, i8 q8): q4 in [0, 15], q8 in [-128, 127].
//      Pairwise int16 result = q4[0]*q8[0] + q4[1]*q8[1] in [-3840, +3810].
//      Since -32768 < -3840 <= val <= +3810 < +32767, signed 16-bit saturation NEVER occurs.
//   2. _mm256_madd_epi16(i16 p, i16 sc): p in [-3840, +3810], 6-bit sc in [0, 63].
//      Pairwise int32 result in [-483840, +480060]; summed 8 times per super-block
//      => |acc| <= 3,870,720 << INT32_MAX (2,147,483,647). Zero overflow.
//   3. Uses b+0_HW (no inner SW prefetch, matching dot_q4k_q8k_4rows_avx2).
inline bool is_c039_opt_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_ENABLE_C039_OPT");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

inline bool is_snake_lpt_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_ENABLE_SNAKE_LPT");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

inline bool is_q4k_vec_epilogue_c047_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_ENABLE_Q4K_VEC_EPILOGUE_C047");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

// Campaign 067: sequential single-row Q4_K streaming for routed MoE (better HW prefetch than 4-row interleave).
inline bool is_moe_rowstream_c067_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_MOE_ROWSTREAM_C067");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

inline bool is_moe_dynamic_sched_c048_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_ENABLE_MOE_DYNAMIC_SCHED_C048");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

inline bool is_routed_v2_c054_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_ROUTED_V2_C054");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

// 0 = legacy (row-ahead T0), 1 = off (no outer PF), 2 = nta256 (256B-ahead NTA)
inline int routed_prefetch_v3_c058_mode() noexcept {
    static const int mode = []() {
        const char* v = std::getenv("WININFER_PREFETCH_V3_C058");
        if (v == nullptr) return 0;
        if (std::strcmp(v, "off") == 0) return 1;
        if (std::strcmp(v, "nta256") == 0) return 2;
        return 0;
    }();
    return mode;
}

// Campaign 061 Part 4: Opt-in dynamic threshold expert skip (tau * max_weight). Default 0 (disabled).
inline f32 moe_tau_skip_c061() noexcept {
    static const f32 tau = []() {
        const char* v = std::getenv("WININFER_MOE_TAU_C061");
        if (v == nullptr) return 0.0f;
        const f32 val = static_cast<f32>(std::atof(v));
        return (val > 0.0f && val < 1.0f) ? val : 0.0f;
    }();
    return tau;
}

// Campaign 062 Part 1: Async M=1..4 GPU shared expert overlapped with CPU routed experts.
inline bool is_gpu_shared_c062_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_GPU_SHARED_C062");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

inline bool is_swiglu_amax_c048_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_ENABLE_SWIGLU_AMAX_C048");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

inline void quantize_row_q8k_256_with_amax(const f32* xb, LocalBlockQ8K& blk, f32 amax) noexcept {
    if (amax <= 0.0f) {
        blk.d = 0.0f;
        std::memset(blk.qs.data(), 0, blk.qs.size());
        std::memset(blk.bsums.data(), 0, blk.bsums.size() * sizeof(i16));
        return;
    }
    const __m256 min_val = _mm256_set1_ps(-127.0f);
    const __m256 max_val = _mm256_set1_ps(127.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    const f32 iscale = 127.0f / amax;
    blk.d = amax / 127.0f;
    const __m256 viscale = _mm256_set1_ps(iscale);

    for (u64 j = 0; j < cpu::kQK_K; j += 32) {
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 0), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 8), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 16), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_min_ps(max_val, _mm256_max_ps(min_val, _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 24), viscale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));

        const __m256i p16_01 = _mm256_packs_epi32(i0, i1);
        const __m256i p16_23 = _mm256_packs_epi32(i2, i3);
        const __m256i p8_raw = _mm256_packs_epi16(p16_01, p16_23);
        const __m256i q8 = _mm256_permutevar8x32_epi32(p8_raw, perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(blk.qs.data() + j), q8);

        const __m256i pairs = _mm256_maddubs_epi16(ones_u8, q8);
        const __m256i quads = _mm256_madd_epi16(pairs, ones_i16);
        const __m256i s0 = _mm256_hadd_epi32(quads, quads);
        const __m256i s1 = _mm256_hadd_epi32(s0, s0);
        blk.bsums[j / 16 + 0] = static_cast<i16>(_mm256_extract_epi32(s1, 0));
        blk.bsums[j / 16 + 1] = static_cast<i16>(_mm256_extract_epi32(s1, 4));
    }
}

template <u32 M>
void dot_q4k_q8k_2rows_m_tokens_avx2_opt(
    const u8* vx0,
    const u8* vx1,
    const LocalBlockQ8K* const* y_ptrs,
    u64 n,
    f32* out0,
    f32* out1) noexcept {
    static_assert(M >= 1 && M <= 4, "M must be in [1, 4]");
    const auto* x0 = reinterpret_cast<const cpu::BlockQ4_K*>(vx0);
    const auto* x1 = reinterpret_cast<const cpu::BlockQ4_K*>(vx1);
    const u64 nb = n / cpu::kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const bool use_vec_epilogue = is_q4k_vec_epilogue_c047_enabled();

    if (use_vec_epilogue) {
        __m128 v_sf0 = _mm_setzero_ps();
        __m128 v_sf1 = _mm_setzero_ps();
        const __m256i z = _mm256_setzero_si256();

        for (u64 b = 0; b < nb; ++b) {
            __m256i acc0[M];
            __m256i acc1[M];
            i32 sm0[M]{};
            i32 sm1[M]{};
            for (u32 m = 0; m < M; ++m) {
                acc0[m] = _mm256_setzero_si256();
                acc1[m] = _mm256_setzero_si256();
            }

            for (u32 g = 0; g < 4; ++g) {
                u32 sc0a = 0, sc1a = 0, m0a = 0, m1a = 0;
                u32 sc0b = 0, sc1b = 0, m0b = 0, m1b = 0;
                unpack_q4k_scales(x0[b].scales, sc0a, sc1a, m0a, m1a, g);
                unpack_q4k_scales(x1[b].scales, sc0b, sc1b, m0b, m1b, g);

                const __m256i q4_p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs + g * 32u));
                const __m256i q4_lo0 = _mm256_and_si256(q4_p0, low_mask);
                const __m256i q4_hi0 = _mm256_and_si256(_mm256_srli_epi16(q4_p0, 4), low_mask);
                const __m256i vsc0a = _mm256_set1_epi16(static_cast<i16>(sc0a));
                const __m256i vsc1a = _mm256_set1_epi16(static_cast<i16>(sc1a));

                const __m256i q4_p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[b].qs + g * 32u));
                const __m256i q4_lo1 = _mm256_and_si256(q4_p1, low_mask);
                const __m256i q4_hi1 = _mm256_and_si256(_mm256_srli_epi16(q4_p1, 4), low_mask);
                const __m256i vsc0b = _mm256_set1_epi16(static_cast<i16>(sc0b));
                const __m256i vsc1b = _mm256_set1_epi16(static_cast<i16>(sc1b));

                for (u32 m = 0; m < M; ++m) {
                    const LocalBlockQ8K& ym = y_ptrs[m][b];
                    const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u));
                    const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u + 32u));

                    acc0[m] = _mm256_add_epi32(acc0[m], _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q4_lo0, q8_lo), vsc0a));
                    acc0[m] = _mm256_add_epi32(acc0[m], _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q4_hi0, q8_hi), vsc1a));

                    acc1[m] = _mm256_add_epi32(acc1[m], _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q4_lo1, q8_lo), vsc0b));
                    acc1[m] = _mm256_add_epi32(acc1[m], _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q4_hi1, q8_hi), vsc1b));

                    const i32 bsum_lo = static_cast<i32>(ym.bsums[g * 4u + 0u]) + static_cast<i32>(ym.bsums[g * 4u + 1u]);
                    const i32 bsum_hi = static_cast<i32>(ym.bsums[g * 4u + 2u]) + static_cast<i32>(ym.bsums[g * 4u + 3u]);
                    sm0[m] += static_cast<i32>(m0a) * bsum_lo + static_cast<i32>(m1a) * bsum_hi;
                    sm1[m] += static_cast<i32>(m0b) * bsum_lo + static_cast<i32>(m1b) * bsum_hi;
                }
            }

            const __m128 d01 = _mm_cvtph_ps(_mm_set_epi16(
                0, 0, 0, 0,
                static_cast<i16>(x1[b].dmin), static_cast<i16>(x0[b].dmin),
                static_cast<i16>(x1[b].d), static_cast<i16>(x0[b].d)));
            const __m128 v_xd0 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(0, 0, 0, 0));
            const __m128 v_xd1 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(1, 1, 1, 1));
            const __m128 v_xdm0 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(2, 2, 2, 2));
            const __m128 v_xdm1 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(3, 3, 3, 3));

            auto hadd4 = [](const __m256i& a0, const __m256i& a1, const __m256i& a2, const __m256i& a3) -> __m128 {
                const __m256i h01 = _mm256_hadd_epi32(a0, a1);
                const __m256i h23 = _mm256_hadd_epi32(a2, a3);
                const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
                const __m128i s128 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256(h0123, 1));
                return _mm_cvtepi32_ps(s128);
            };

            const __m128 v_acc0 = hadd4(
                acc0[0], (M >= 2) ? acc0[1] : z, (M >= 3) ? acc0[2] : z, (M >= 4) ? acc0[3] : z);
            const __m128 v_acc1 = hadd4(
                acc1[0], (M >= 2) ? acc1[1] : z, (M >= 3) ? acc1[2] : z, (M >= 4) ? acc1[3] : z);

            const __m128 v_yd = _mm_set_ps(
                (M >= 4) ? y_ptrs[3][b].d : 0.0f,
                (M >= 3) ? y_ptrs[2][b].d : 0.0f,
                (M >= 2) ? y_ptrs[1][b].d : 0.0f,
                y_ptrs[0][b].d);
            const __m128 v_sm0 = _mm_cvtepi32_ps(_mm_set_epi32(
                (M >= 4) ? sm0[3] : 0, (M >= 3) ? sm0[2] : 0, (M >= 2) ? sm0[1] : 0, sm0[0]));
            const __m128 v_sm1 = _mm_cvtepi32_ps(_mm_set_epi32(
                (M >= 4) ? sm1[3] : 0, (M >= 3) ? sm1[2] : 0, (M >= 2) ? sm1[1] : 0, sm1[0]));

            v_sf0 = _mm_add_ps(v_sf0, _mm_sub_ps(
                _mm_mul_ps(_mm_mul_ps(v_xd0, v_yd), v_acc0),
                _mm_mul_ps(_mm_mul_ps(v_xdm0, v_yd), v_sm0)));
            v_sf1 = _mm_add_ps(v_sf1, _mm_sub_ps(
                _mm_mul_ps(_mm_mul_ps(v_xd1, v_yd), v_acc1),
                _mm_mul_ps(_mm_mul_ps(v_xdm1, v_yd), v_sm1)));
        }

        alignas(16) f32 r0[4]{};
        alignas(16) f32 r1[4]{};
        _mm_store_ps(r0, v_sf0);
        _mm_store_ps(r1, v_sf1);
        for (u32 m = 0; m < M; ++m) {
            out0[m] = r0[m];
            out1[m] = r1[m];
        }
        return;
    }

    f32 sf0[M]{};
    f32 sf1[M]{};

    for (u64 b = 0; b < nb; ++b) {
        const __m128 d01 = _mm_cvtph_ps(_mm_set_epi16(
            0, 0, 0, 0,
            static_cast<i16>(x1[b].dmin), static_cast<i16>(x0[b].dmin),
            static_cast<i16>(x1[b].d), static_cast<i16>(x0[b].d)));
        alignas(16) f32 dvals[4]{};
        _mm_store_ps(dvals, d01);
        const f32 xd0 = dvals[0];
        const f32 xd1 = dvals[1];
        const f32 xdmin0 = dvals[2];
        const f32 xdmin1 = dvals[3];

        __m256i acc0[M];
        __m256i acc1[M];
        i32 sm0[M]{};
        i32 sm1[M]{};
        for (u32 m = 0; m < M; ++m) {
            acc0[m] = _mm256_setzero_si256();
            acc1[m] = _mm256_setzero_si256();
        }

        for (u32 g = 0; g < 4; ++g) {
            u32 sc0a = 0, sc1a = 0, m0a = 0, m1a = 0;
            u32 sc0b = 0, sc1b = 0, m0b = 0, m1b = 0;
            unpack_q4k_scales(x0[b].scales, sc0a, sc1a, m0a, m1a, g);
            unpack_q4k_scales(x1[b].scales, sc0b, sc1b, m0b, m1b, g);

            const __m256i q4_p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs + g * 32u));
            const __m256i q4_lo0 = _mm256_and_si256(q4_p0, low_mask);
            const __m256i q4_hi0 = _mm256_and_si256(_mm256_srli_epi16(q4_p0, 4), low_mask);
            const __m256i vsc0a = _mm256_set1_epi16(static_cast<i16>(sc0a));
            const __m256i vsc1a = _mm256_set1_epi16(static_cast<i16>(sc1a));

            const __m256i q4_p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[b].qs + g * 32u));
            const __m256i q4_lo1 = _mm256_and_si256(q4_p1, low_mask);
            const __m256i q4_hi1 = _mm256_and_si256(_mm256_srli_epi16(q4_p1, 4), low_mask);
            const __m256i vsc0b = _mm256_set1_epi16(static_cast<i16>(sc0b));
            const __m256i vsc1b = _mm256_set1_epi16(static_cast<i16>(sc1b));

            for (u32 m = 0; m < M; ++m) {
                const LocalBlockQ8K& ym = y_ptrs[m][b];
                const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u));
                const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u + 32u));

                acc0[m] = _mm256_add_epi32(acc0[m], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_lo0, q8_lo), vsc0a));
                acc0[m] = _mm256_add_epi32(acc0[m], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_hi0, q8_hi), vsc1a));

                acc1[m] = _mm256_add_epi32(acc1[m], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_lo1, q8_lo), vsc0b));
                acc1[m] = _mm256_add_epi32(acc1[m], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_hi1, q8_hi), vsc1b));

                const i32 bsum_lo = static_cast<i32>(ym.bsums[g * 4u + 0u]) + static_cast<i32>(ym.bsums[g * 4u + 1u]);
                const i32 bsum_hi = static_cast<i32>(ym.bsums[g * 4u + 2u]) + static_cast<i32>(ym.bsums[g * 4u + 3u]);
                sm0[m] += static_cast<i32>(m0a) * bsum_lo + static_cast<i32>(m1a) * bsum_hi;
                sm1[m] += static_cast<i32>(m0b) * bsum_lo + static_cast<i32>(m1b) * bsum_hi;
            }
        }

        for (u32 m = 0; m < M; ++m) {
            const f32 yd = y_ptrs[m][b].d;
            sf0[m] += (xd0 * yd) * static_cast<f32>(hsum_epi32(acc0[m])) - (xdmin0 * yd) * static_cast<f32>(sm0[m]);
            sf1[m] += (xd1 * yd) * static_cast<f32>(hsum_epi32(acc1[m])) - (xdmin1 * yd) * static_cast<f32>(sm1[m]);
        }
    }

    for (u32 m = 0; m < M; ++m) {
        out0[m] = sf0[m];
        out1[m] = sf1[m];
    }
}

// Campaign 039: Eliminates YMM spills (<= 14 live YMMs by splitting x0/x1 within g)
// and replaces all 2*M scalar hsum_epi32 calls + dvals stack round-trip with
// vectorized 4-way _mm256_hadd_epi32 + __m128 F16C accumulation.
template <u32 M>
void dot_q4k_q8k_2rows_m_tokens_avx2_c039(
    const u8* vx0,
    const u8* vx1,
    const LocalBlockQ8K* const* y_ptrs,
    u64 n,
    f32* out0,
    f32* out1) noexcept {
    static_assert(M >= 1 && M <= 4, "M must be in [1, 4]");
    const auto* x0 = reinterpret_cast<const cpu::BlockQ4_K*>(vx0);
    const auto* x1 = reinterpret_cast<const cpu::BlockQ4_K*>(vx1);
    const u64 nb = n / cpu::kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    __m128 v_sf0 = _mm_setzero_ps();
    __m128 v_sf1 = _mm_setzero_ps();

    for (u64 b = 0; b < nb; ++b) {
        const __m128 d01 = _mm_cvtph_ps(_mm_set_epi16(
            0, 0, 0, 0,
            static_cast<i16>(x1[b].dmin), static_cast<i16>(x0[b].dmin),
            static_cast<i16>(x1[b].d), static_cast<i16>(x0[b].d)));
        const __m128 v_xd0 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(0, 0, 0, 0));
        const __m128 v_xd1 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(1, 1, 1, 1));
        const __m128 v_xdm0 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(2, 2, 2, 2));
        const __m128 v_xdm1 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(3, 3, 3, 3));

        __m256i acc0[M];
        __m256i acc1[M];
        i32 sm0[M]{};
        i32 sm1[M]{};
        for (u32 m = 0; m < M; ++m) {
            acc0[m] = _mm256_setzero_si256();
            acc1[m] = _mm256_setzero_si256();
        }

        for (u32 g = 0; g < 4; ++g) {
            u32 sc0a = 0, sc1a = 0, m0a = 0, m1a = 0;
            u32 sc0b = 0, sc1b = 0, m0b = 0, m1b = 0;
            unpack_q4k_scales(x0[b].scales, sc0a, sc1a, m0a, m1a, g);
            unpack_q4k_scales(x1[b].scales, sc0b, sc1b, m0b, m1b, g);
            const __m256i q4_p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs + g * 32u));
            const __m256i q4_p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[b].qs + g * 32u));
            const __m256i q4_lo0 = _mm256_and_si256(q4_p0, low_mask);
            const __m256i q4_hi0 = _mm256_and_si256(_mm256_srli_epi16(q4_p0, 4), low_mask);
            const __m256i q4_lo1 = _mm256_and_si256(q4_p1, low_mask);
            const __m256i q4_hi1 = _mm256_and_si256(_mm256_srli_epi16(q4_p1, 4), low_mask);
            const __m256i vsc0a = _mm256_set1_epi16(static_cast<i16>(sc0a));
            const __m256i vsc1a = _mm256_set1_epi16(static_cast<i16>(sc1a));
            const __m256i vsc0b = _mm256_set1_epi16(static_cast<i16>(sc0b));
            const __m256i vsc1b = _mm256_set1_epi16(static_cast<i16>(sc1b));
            for (u32 m = 0; m < M; ++m) {
                const LocalBlockQ8K& ym = y_ptrs[m][b];
                const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u));
                const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u + 32u));
                const i32 bsum_lo = static_cast<i32>(ym.bsums[g * 4u + 0u]) + static_cast<i32>(ym.bsums[g * 4u + 1u]);
                const i32 bsum_hi = static_cast<i32>(ym.bsums[g * 4u + 2u]) + static_cast<i32>(ym.bsums[g * 4u + 3u]);
                acc0[m] = _mm256_add_epi32(acc0[m], _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo0, q8_lo), vsc0a),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi0, q8_hi), vsc1a)));
                acc1[m] = _mm256_add_epi32(acc1[m], _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo1, q8_lo), vsc0b),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi1, q8_hi), vsc1b)));
                sm0[m] += static_cast<i32>(m0a) * bsum_lo + static_cast<i32>(m1a) * bsum_hi;
                sm1[m] += static_cast<i32>(m0b) * bsum_lo + static_cast<i32>(m1b) * bsum_hi;
            }
        }

        auto hadd4 = [](const __m256i& a0, const __m256i& a1, const __m256i& a2, const __m256i& a3) -> __m128 {
            const __m256i h01 = _mm256_hadd_epi32(a0, a1);
            const __m256i h23 = _mm256_hadd_epi32(a2, a3);
            const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
            const __m128i s128 = _mm_add_epi32(
                _mm256_castsi256_si128(h0123),
                _mm256_extracti128_si256(h0123, 1));
            return _mm_cvtepi32_ps(s128);
        };

        const __m256i z = _mm256_setzero_si256();
        const __m128 v_acc0 = hadd4(
            acc0[0],
            (M >= 2) ? acc0[1] : z,
            (M >= 3) ? acc0[2] : z,
            (M >= 4) ? acc0[3] : z);
        const __m128 v_acc1 = hadd4(
            acc1[0],
            (M >= 2) ? acc1[1] : z,
            (M >= 3) ? acc1[2] : z,
            (M >= 4) ? acc1[3] : z);

        const __m128 v_yd = _mm_set_ps(
            (M >= 4) ? y_ptrs[3][b].d : 0.0f,
            (M >= 3) ? y_ptrs[2][b].d : 0.0f,
            (M >= 2) ? y_ptrs[1][b].d : 0.0f,
            y_ptrs[0][b].d);
        const __m128 v_sm0 = _mm_cvtepi32_ps(_mm_set_epi32(
            (M >= 4) ? sm0[3] : 0, (M >= 3) ? sm0[2] : 0, (M >= 2) ? sm0[1] : 0, sm0[0]));
        const __m128 v_sm1 = _mm_cvtepi32_ps(_mm_set_epi32(
            (M >= 4) ? sm1[3] : 0, (M >= 3) ? sm1[2] : 0, (M >= 2) ? sm1[1] : 0, sm1[0]));

        v_sf0 = _mm_add_ps(v_sf0, _mm_sub_ps(
            _mm_mul_ps(_mm_mul_ps(v_xd0, v_yd), v_acc0),
            _mm_mul_ps(_mm_mul_ps(v_xdm0, v_yd), v_sm0)));
        v_sf1 = _mm_add_ps(v_sf1, _mm_sub_ps(
            _mm_mul_ps(_mm_mul_ps(v_xd1, v_yd), v_acc1),
            _mm_mul_ps(_mm_mul_ps(v_xdm1, v_yd), v_sm1)));
    }

    alignas(16) f32 r0[4]{};
    alignas(16) f32 r1[4]{};
    _mm_store_ps(r0, v_sf0);
    _mm_store_ps(r1, v_sf1);
    for (u32 m = 0; m < M; ++m) {
        out0[m] = r0[m];
        out1[m] = r1[m];
    }
}

// Single-pass 2-row x M-token (M in [5, 8]) Q4_K x Q8_K kernel:
// unpacks each Q4_K block once per pair of rows instead of re-reading across 2 passes of M=4.
template <u32 M>
void dot_q4k_q8k_2rows_m8_onepass_impl(
    const u8* vx0,
    const u8* vx1,
    const LocalBlockQ8K* const* y_ptrs,
    u64 n,
    f32* out0,
    f32* out1) noexcept {
    static_assert(M >= 5 && M <= 8, "M must be in [5, 8]");
    const auto* x0 = reinterpret_cast<const cpu::BlockQ4_K*>(vx0);
    const auto* x1 = reinterpret_cast<const cpu::BlockQ4_K*>(vx1);
    const u64 nb = n / cpu::kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    __m128 v_sf0a = _mm_setzero_ps();
    __m128 v_sf1a = _mm_setzero_ps();
    __m128 v_sf0b = _mm_setzero_ps();
    __m128 v_sf1b = _mm_setzero_ps();

    auto hadd4 = [](const __m256i& a0, const __m256i& a1, const __m256i& a2, const __m256i& a3) -> __m128 {
        const __m256i h01 = _mm256_hadd_epi32(a0, a1);
        const __m256i h23 = _mm256_hadd_epi32(a2, a3);
        const __m256i h0123 = _mm256_hadd_epi32(h01, h23);
        const __m128i s128 = _mm_add_epi32(
            _mm256_castsi256_si128(h0123),
            _mm256_extracti128_si256(h0123, 1));
        return _mm_cvtepi32_ps(s128);
    };
    const __m256i z = _mm256_setzero_si256();

    for (u64 b = 0; b < nb; ++b) {
        __m256i acc0[M];
        __m256i acc1[M];
        i32 sm0[M]{};
        i32 sm1[M]{};
        for (u32 m = 0; m < M; ++m) {
            acc0[m] = _mm256_setzero_si256();
            acc1[m] = _mm256_setzero_si256();
        }

        for (u32 g = 0; g < 4; ++g) {
            u32 sc0a = 0, sc1a = 0, m0a = 0, m1a = 0;
            u32 sc0b = 0, sc1b = 0, m0b = 0, m1b = 0;
            unpack_q4k_scales(x0[b].scales, sc0a, sc1a, m0a, m1a, g);
            unpack_q4k_scales(x1[b].scales, sc0b, sc1b, m0b, m1b, g);
            const __m256i q4_p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs + g * 32u));
            const __m256i q4_p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[b].qs + g * 32u));
            const __m256i q4_lo0 = _mm256_and_si256(q4_p0, low_mask);
            const __m256i q4_hi0 = _mm256_and_si256(_mm256_srli_epi16(q4_p0, 4), low_mask);
            const __m256i q4_lo1 = _mm256_and_si256(q4_p1, low_mask);
            const __m256i q4_hi1 = _mm256_and_si256(_mm256_srli_epi16(q4_p1, 4), low_mask);
            const __m256i vsc0a = _mm256_set1_epi16(static_cast<i16>(sc0a));
            const __m256i vsc1a = _mm256_set1_epi16(static_cast<i16>(sc1a));
            const __m256i vsc0b = _mm256_set1_epi16(static_cast<i16>(sc0b));
            const __m256i vsc1b = _mm256_set1_epi16(static_cast<i16>(sc1b));

            for (u32 m = 0; m < M; ++m) {
                const LocalBlockQ8K& ym = y_ptrs[m][b];
                const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u));
                const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u + 32u));
                const i32 bsum_lo = static_cast<i32>(ym.bsums[g * 4u + 0u]) + static_cast<i32>(ym.bsums[g * 4u + 1u]);
                const i32 bsum_hi = static_cast<i32>(ym.bsums[g * 4u + 2u]) + static_cast<i32>(ym.bsums[g * 4u + 3u]);
                acc0[m] = _mm256_add_epi32(acc0[m], _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo0, q8_lo), vsc0a),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi0, q8_hi), vsc1a)));
                acc1[m] = _mm256_add_epi32(acc1[m], _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo1, q8_lo), vsc0b),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi1, q8_hi), vsc1b)));
                sm0[m] += static_cast<i32>(m0a) * bsum_lo + static_cast<i32>(m1a) * bsum_hi;
                sm1[m] += static_cast<i32>(m0b) * bsum_lo + static_cast<i32>(m1b) * bsum_hi;
            }
        }

        const __m128 d01 = _mm_cvtph_ps(_mm_set_epi16(
            0, 0, 0, 0,
            static_cast<i16>(x1[b].dmin), static_cast<i16>(x0[b].dmin),
            static_cast<i16>(x1[b].d), static_cast<i16>(x0[b].d)));
        const __m128 v_xd0 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(0, 0, 0, 0));
        const __m128 v_xd1 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(1, 1, 1, 1));
        const __m128 v_xdm0 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(2, 2, 2, 2));
        const __m128 v_xdm1 = _mm_shuffle_ps(d01, d01, _MM_SHUFFLE(3, 3, 3, 3));

        const __m128 v_yda = _mm_set_ps(
            y_ptrs[3][b].d, y_ptrs[2][b].d, y_ptrs[1][b].d, y_ptrs[0][b].d);
        v_sf0a = _mm_add_ps(v_sf0a, _mm_sub_ps(
            _mm_mul_ps(_mm_mul_ps(v_xd0, v_yda), hadd4(acc0[0], acc0[1], acc0[2], acc0[3])),
            _mm_mul_ps(_mm_mul_ps(v_xdm0, v_yda), _mm_cvtepi32_ps(_mm_set_epi32(sm0[3], sm0[2], sm0[1], sm0[0])))));
        v_sf1a = _mm_add_ps(v_sf1a, _mm_sub_ps(
            _mm_mul_ps(_mm_mul_ps(v_xd1, v_yda), hadd4(acc1[0], acc1[1], acc1[2], acc1[3])),
            _mm_mul_ps(_mm_mul_ps(v_xdm1, v_yda), _mm_cvtepi32_ps(_mm_set_epi32(sm1[3], sm1[2], sm1[1], sm1[0])))));

        const __m128 v_ydb = _mm_set_ps(
            (M >= 8) ? y_ptrs[7][b].d : 0.0f,
            (M >= 7) ? y_ptrs[6][b].d : 0.0f,
            (M >= 6) ? y_ptrs[5][b].d : 0.0f,
            y_ptrs[4][b].d);
        v_sf0b = _mm_add_ps(v_sf0b, _mm_sub_ps(
            _mm_mul_ps(_mm_mul_ps(v_xd0, v_ydb), hadd4(
                acc0[4],
                (M >= 6) ? acc0[5] : z,
                (M >= 7) ? acc0[6] : z,
                (M >= 8) ? acc0[7] : z)),
            _mm_mul_ps(_mm_mul_ps(v_xdm0, v_ydb), _mm_cvtepi32_ps(_mm_set_epi32(
                (M >= 8) ? sm0[7] : 0, (M >= 7) ? sm0[6] : 0, (M >= 6) ? sm0[5] : 0, sm0[4])))));
        v_sf1b = _mm_add_ps(v_sf1b, _mm_sub_ps(
            _mm_mul_ps(_mm_mul_ps(v_xd1, v_ydb), hadd4(
                acc1[4],
                (M >= 6) ? acc1[5] : z,
                (M >= 7) ? acc1[6] : z,
                (M >= 8) ? acc1[7] : z)),
            _mm_mul_ps(_mm_mul_ps(v_xdm1, v_ydb), _mm_cvtepi32_ps(_mm_set_epi32(
                (M >= 8) ? sm1[7] : 0, (M >= 7) ? sm1[6] : 0, (M >= 6) ? sm1[5] : 0, sm1[4])))));
    }

    alignas(16) f32 r0[8]{};
    alignas(16) f32 r1[8]{};
    _mm_store_ps(r0, v_sf0a);
    _mm_store_ps(r0 + 4, v_sf0b);
    _mm_store_ps(r1, v_sf1a);
    _mm_store_ps(r1 + 4, v_sf1b);
    for (u32 m = 0; m < M; ++m) {
        out0[m] = r0[m];
        out1[m] = r1[m];
    }
}

void dot_q4k_q8k_2rows_m_tokens_avx2(
    const u8* vx0,
    const u8* vx1,
    const LocalBlockQ8K* const* y_ptrs,
    u32 m_count,
    u64 n,
    f32* out0,
    f32* out1) noexcept;

void dot_q4k_q8k_2rows_m8_onepass_avx2(
    const u8* vx0,
    const u8* vx1,
    const LocalBlockQ8K* const* y_ptrs,
    u32 m_count,
    u64 n,
    f32* out0,
    f32* out1) noexcept {
    switch (m_count) {
        case 5: dot_q4k_q8k_2rows_m8_onepass_impl<5>(vx0, vx1, y_ptrs, n, out0, out1); return;
        case 6: dot_q4k_q8k_2rows_m8_onepass_impl<6>(vx0, vx1, y_ptrs, n, out0, out1); return;
        case 7: dot_q4k_q8k_2rows_m8_onepass_impl<7>(vx0, vx1, y_ptrs, n, out0, out1); return;
        case 8: dot_q4k_q8k_2rows_m8_onepass_impl<8>(vx0, vx1, y_ptrs, n, out0, out1); return;
        default: break;
    }
    dot_q4k_q8k_2rows_m_tokens_avx2(vx0, vx1, y_ptrs, (std::min)(m_count, 4u), n, out0, out1);
    if (m_count > 4u) {
        dot_q4k_q8k_2rows_m_tokens_avx2(vx0, vx1, y_ptrs + 4u, m_count - 4u, n, out0 + 4u, out1 + 4u);
    }
}

void dot_q4k_q8k_2rows_m_tokens_avx2(
    const u8* vx0,
    const u8* vx1,
    const LocalBlockQ8K* const* y_ptrs,
    u32 m_count,
    u64 n,
    f32* out0,
    f32* out1) noexcept {
    if (!is_moe_kernel_opt_disabled()) {
        if (is_c039_opt_enabled()) {
            switch (m_count) {
                case 1: dot_q4k_q8k_2rows_m_tokens_avx2_c039<1>(vx0, vx1, y_ptrs, n, out0, out1); return;
                case 2: dot_q4k_q8k_2rows_m_tokens_avx2_c039<2>(vx0, vx1, y_ptrs, n, out0, out1); return;
                case 3: dot_q4k_q8k_2rows_m_tokens_avx2_c039<3>(vx0, vx1, y_ptrs, n, out0, out1); return;
                case 4: dot_q4k_q8k_2rows_m_tokens_avx2_c039<4>(vx0, vx1, y_ptrs, n, out0, out1); return;
                default: break;
            }
        }
        switch (m_count) {
            case 1: dot_q4k_q8k_2rows_m_tokens_avx2_opt<1>(vx0, vx1, y_ptrs, n, out0, out1); return;
            case 2: dot_q4k_q8k_2rows_m_tokens_avx2_opt<2>(vx0, vx1, y_ptrs, n, out0, out1); return;
            case 3: dot_q4k_q8k_2rows_m_tokens_avx2_opt<3>(vx0, vx1, y_ptrs, n, out0, out1); return;
            case 4: dot_q4k_q8k_2rows_m_tokens_avx2_opt<4>(vx0, vx1, y_ptrs, n, out0, out1); return;
            default: break;
        }
    }
    const auto* x0 = reinterpret_cast<const cpu::BlockQ4_K*>(vx0);
    const auto* x1 = reinterpret_cast<const cpu::BlockQ4_K*>(vx1);
    const u64 nb = n / cpu::kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);

    f32 sf0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    f32 sf1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u64 b = 0; b < nb; ++b) {
        const f32 xd0 = cpu::fp16_to_fp32(x0[b].d);
        const f32 xdmin0 = cpu::fp16_to_fp32(x0[b].dmin);
        const f32 xd1 = cpu::fp16_to_fp32(x1[b].d);
        const f32 xdmin1 = cpu::fp16_to_fp32(x1[b].dmin);

        __m256i acc0[4] = {
            _mm256_setzero_si256(), _mm256_setzero_si256(),
            _mm256_setzero_si256(), _mm256_setzero_si256()
        };
        __m256i acc1[4] = {
            _mm256_setzero_si256(), _mm256_setzero_si256(),
            _mm256_setzero_si256(), _mm256_setzero_si256()
        };
        i32 sm0[4] = {0, 0, 0, 0};
        i32 sm1[4] = {0, 0, 0, 0};

        for (u32 g = 0; g < 4; ++g) {
            u32 sc0a = 0, sc1a = 0, m0a = 0, m1a = 0;
            u32 sc0b = 0, sc1b = 0, m0b = 0, m1b = 0;
            unpack_q4k_scales(x0[b].scales, sc0a, sc1a, m0a, m1a, g);
            unpack_q4k_scales(x1[b].scales, sc0b, sc1b, m0b, m1b, g);

            const __m256i q4_p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[b].qs + g * 32u));
            const __m256i q4_lo0 = _mm256_and_si256(q4_p0, low_mask);
            const __m256i q4_hi0 = _mm256_and_si256(_mm256_srli_epi16(q4_p0, 4), low_mask);
            const __m256i vsc0a = _mm256_set1_epi16(static_cast<i16>(sc0a));
            const __m256i vsc1a = _mm256_set1_epi16(static_cast<i16>(sc1a));

            const __m256i q4_p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[b].qs + g * 32u));
            const __m256i q4_lo1 = _mm256_and_si256(q4_p1, low_mask);
            const __m256i q4_hi1 = _mm256_and_si256(_mm256_srli_epi16(q4_p1, 4), low_mask);
            const __m256i vsc0b = _mm256_set1_epi16(static_cast<i16>(sc0b));
            const __m256i vsc1b = _mm256_set1_epi16(static_cast<i16>(sc1b));

            for (u32 m = 0; m < m_count; ++m) {
                const LocalBlockQ8K& ym = y_ptrs[m][b];
                const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u));
                const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u + 32u));

                acc0[m] = _mm256_add_epi32(acc0[m], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_lo0, q8_lo), vsc0a));
                acc0[m] = _mm256_add_epi32(acc0[m], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_hi0, q8_hi), vsc1a));

                acc1[m] = _mm256_add_epi32(acc1[m], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_lo1, q8_lo), vsc0b));
                acc1[m] = _mm256_add_epi32(acc1[m], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_hi1, q8_hi), vsc1b));

                const i32 bsum_lo = static_cast<i32>(ym.bsums[g * 4u + 0u]) + static_cast<i32>(ym.bsums[g * 4u + 1u]);
                const i32 bsum_hi = static_cast<i32>(ym.bsums[g * 4u + 2u]) + static_cast<i32>(ym.bsums[g * 4u + 3u]);
                sm0[m] += static_cast<i32>(m0a) * bsum_lo + static_cast<i32>(m1a) * bsum_hi;
                sm1[m] += static_cast<i32>(m0b) * bsum_lo + static_cast<i32>(m1b) * bsum_hi;
            }
        }

        for (u32 m = 0; m < m_count; ++m) {
            const f32 yd = y_ptrs[m][b].d;
            sf0[m] += (xd0 * yd) * static_cast<f32>(hsum_epi32(acc0[m])) - (xdmin0 * yd) * static_cast<f32>(sm0[m]);
            sf1[m] += (xd1 * yd) * static_cast<f32>(hsum_epi32(acc1[m])) - (xdmin1 * yd) * static_cast<f32>(sm1[m]);
        }
    }

    for (u32 m = 0; m < m_count; ++m) {
        out0[m] = sf0[m];
        out1[m] = sf1[m];
    }
}

// Reads a single Q4_K weight row ONCE and dots it against up to 4 Q8_K activation vectors.
void dot_q4k_q8k_m_tokens_avx2(
    const u8* vx,
    const LocalBlockQ8K* const* y_ptrs,
    u32 m_count,
    u64 n,
    f32* out_vals) noexcept {
    const auto* x = reinterpret_cast<const cpu::BlockQ4_K*>(vx);
    const u64 nb = n / cpu::kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    f32 sf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (u64 b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(&x[b + 1]), _MM_HINT_T0);
        }
        const f32 xd = cpu::fp16_to_fp32(x[b].d);
        const f32 xdmin = cpu::fp16_to_fp32(x[b].dmin);

        __m256i acc[4] = {
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
            _mm256_setzero_si256(),
            _mm256_setzero_si256()
        };
        i32 sm[4] = {0, 0, 0, 0};

        for (u32 g = 0; g < 4; ++g) {
            u32 sc0 = 0, sc1 = 0, m0 = 0, m1 = 0;
            unpack_q4k_scales(x[b].scales, sc0, sc1, m0, m1, g);

            const __m256i q4_p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs + g * 32u));
            const __m256i q4_lo = _mm256_and_si256(q4_p, low_mask);
            const __m256i q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_p, 4), low_mask);
            const __m256i vsc0 = _mm256_set1_epi32(static_cast<i32>(sc0));
            const __m256i vsc1 = _mm256_set1_epi32(static_cast<i32>(sc1));

            for (u32 m = 0; m < m_count; ++m) {
                const LocalBlockQ8K& ym = y_ptrs[m][b];
                const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u));
                const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ym.qs.data() + g * 64u + 32u));
                const __m256i s32_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo, q8_lo), ones16);
                const __m256i s32_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi, q8_hi), ones16);
                acc[m] = _mm256_add_epi32(acc[m], _mm256_mullo_epi32(s32_lo, vsc0));
                acc[m] = _mm256_add_epi32(acc[m], _mm256_mullo_epi32(s32_hi, vsc1));

                const i32 bsum_lo = static_cast<i32>(ym.bsums[g * 4u + 0u]) + static_cast<i32>(ym.bsums[g * 4u + 1u]);
                const i32 bsum_hi = static_cast<i32>(ym.bsums[g * 4u + 2u]) + static_cast<i32>(ym.bsums[g * 4u + 3u]);
                sm[m] += static_cast<i32>(m0) * bsum_lo + static_cast<i32>(m1) * bsum_hi;
            }
        }

        for (u32 m = 0; m < m_count; ++m) {
            const f32 yd = y_ptrs[m][b].d;
            sf[m] += (xd * yd) * static_cast<f32>(hsum_epi32(acc[m])) - (xdmin * yd) * static_cast<f32>(sm[m]);
        }
    }

    for (u32 m = 0; m < m_count; ++m) {
        out_vals[m] = sf[m];
    }
}

u64 resolve_expert_stride(u64 explicit_stride, u32 ggml_type_id, u64 rows, u64 cols) noexcept {
    if (explicit_stride != 0) {
        return explicit_stride;
    }
    const u64 row_bytes = moe_ggml_row_bytes(ggml_type_id, cols);
    return row_bytes * rows;
}

bool is_supported_moe_type(u32 ggml_type_id) noexcept {
    switch (ggml_type_id) {
        case cpu::kGGMLTypeF32:
        case cpu::kGGMLTypeF16:
        case cpu::kGGMLTypeBF16:
        case kTypeQ4_0:
        case cpu::kGGMLTypeQ8_0:
        case cpu::kGGMLTypeQ2_K:
        case cpu::kGGMLTypeQ3_K:
        case cpu::kGGMLTypeQ4_K:
        case cpu::kGGMLTypeQ6_K:
        case cpu::kGGMLTypeIQ4_NL:
        case cpu::kGGMLTypeIQ4_XS:
        case cpu::kGGMLTypeQ5_0:
        case cpu::kGGMLTypeQ5_1:
        case cpu::kGGMLTypeQ5_K:
            return true;
        default:
            return false;
    }
}

}  // namespace

Status select_top_k_experts(
    const f32* logits,
    u32 num_experts,
    u32 top_k,
    bool norm_topk_prob,
    u32* out_indices,
    f32* out_weights) {
    if (logits == nullptr || out_indices == nullptr || out_weights == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "select_top_k_experts: null pointer");
    }
    if (num_experts == 0 || top_k == 0 || top_k > num_experts) {
        return Status::error(StatusCode::InvalidArgument, "select_top_k_experts: invalid num_experts or top_k");
    }

    std::vector<f32> probs(num_experts);
    cpu::softmax_f32(logits, probs.data(), num_experts);

    std::vector<std::pair<f32, u32>> scored(num_experts);
    for (u32 i = 0; i < num_experts; ++i) {
        scored[i] = {probs[i], i};
    }

    std::partial_sort(
        scored.begin(),
        scored.begin() + static_cast<std::ptrdiff_t>(top_k),
        scored.end(),
        [](const std::pair<f32, u32>& a, const std::pair<f32, u32>& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });

    f32 weight_sum = 0.0f;
    for (u32 k = 0; k < top_k; ++k) {
        out_weights[k] = scored[k].first;
        out_indices[k] = scored[k].second;
        weight_sum += scored[k].first;
    }

    if (norm_topk_prob && weight_sum > 0.0f) {
        const f32 inv_sum = 1.0f / weight_sum;
        for (u32 k = 0; k < top_k; ++k) {
            out_weights[k] *= inv_sum;
        }
    }

    return Status::ok();
}

Status run_moe_layer(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input,
    f32* output,
    MoeWorkspace& ws) {
    if (input == nullptr || output == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer: null input/output");
    }
    if (weights.router_weight == nullptr ||
        weights.gate_exps_data == nullptr ||
        weights.up_exps_data == nullptr ||
        weights.down_exps_data == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer: missing required weight pointers");
    }
    if (weights.hidden_size == 0 || weights.moe_intermediate_size == 0 ||
        weights.num_experts == 0 || weights.top_k == 0 || weights.top_k > weights.num_experts) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer: invalid layer dimensions");
    }
    if (!is_supported_moe_type(weights.gate_exps_type) ||
        !is_supported_moe_type(weights.up_exps_type) ||
        !is_supported_moe_type(weights.down_exps_type)) {
        return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer: unsupported expert tensor type");
    }

    ws.ensure(
        weights.num_experts,
        weights.top_k,
        weights.hidden_size,
        weights.moe_intermediate_size,
        weights.shared_intermediate_size);
    ++ws.total_dispatches;

    // 0. Launch GPU shared expert asynchronously BEFORE router/routed_experts so it overlaps behind CPU MoE
    bool shared_launched_on_gpu = false;
    if (ws.cuda_backend != nullptr && ws.cuda_backend->is_available() &&
        weights.shared_gate_vram.valid() && weights.shared_up_vram.valid() && weights.shared_down_vram.valid() &&
        weights.shared_intermediate_size > 0) {
        if (ws.shared_gpu_out.size() < weights.hidden_size) {
            ws.shared_gpu_out.resize(weights.hidden_size);
        }
        Status sst = ws.cuda_backend->shared_expert_async(
            weights.shared_gate_vram, weights.shared_gate_type,
            weights.shared_up_vram, weights.shared_up_type,
            weights.shared_down_vram, weights.shared_down_type,
            input, weights.hidden_size, weights.shared_intermediate_size);
        if (sst.is_ok()) {
            shared_launched_on_gpu = true;
        }
    }

    // 1. Optional APEX/STEP confidence-driven prefetch (non-authoritative: hints only)
    if (ws.predictor != nullptr && ws.predictor->config().enabled) {
        const u64 gs = resolve_expert_stride(
            weights.gate_expert_stride_bytes, weights.gate_exps_type, weights.moe_intermediate_size, weights.hidden_size);
        const u64 us = resolve_expert_stride(
            weights.up_expert_stride_bytes, weights.up_exps_type, weights.moe_intermediate_size, weights.hidden_size);
        const u64 ds = resolve_expert_stride(
            weights.down_expert_stride_bytes, weights.down_exps_type, weights.hidden_size, weights.moe_intermediate_size);
        ws.predictor->prefetch_experts(
            ws.layer_idx,
            weights.gate_exps_data, gs,
            weights.up_exps_data, us,
            weights.down_exps_data, ds,
            ws.predictor->config().prefetch_budget);
    }

    // 1b. Router GEMV + zero-alloc top-k softmax selection (authoritative)
    const auto t_r0 = ws.profile_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    Status st = cpu::gemv_quant_avx2(
        pool,
        weights.router_ggml_type,
        weights.router_weight,
        input,
        ws.router_logits.data(),
        weights.num_experts,
        weights.hidden_size);
    if (!st.is_ok()) {
        return st;
    }

    {
        f32 max_logit = ws.router_logits[0];
        for (u32 i = 1; i < weights.num_experts; ++i) {
            if (ws.router_logits[i] > max_logit) {
                max_logit = ws.router_logits[i];
            }
        }
        f32 sum_exp = 0.0f;
        for (u32 i = 0; i < weights.num_experts; ++i) {
            const f32 e = std::exp(ws.router_logits[i] - max_logit);
            ws.router_logits[i] = e;
            sum_exp += e;
        }
        const f32 inv_sum_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (u32 i = 0; i < weights.num_experts; ++i) {
            ws.router_logits[i] *= inv_sum_exp;
        }

        for (u32 k = 0; k < weights.top_k; ++k) {
            ws.selected_weights[k] = -1.0f;
            ws.selected_indices[k] = 0;
        }
        for (u32 i = 0; i < weights.num_experts; ++i) {
            const f32 p = ws.router_logits[i];
            if (p <= ws.selected_weights[weights.top_k - 1u]) {
                continue;
            }
            u32 pos = weights.top_k - 1u;
            while (pos > 0 && p > ws.selected_weights[pos - 1u]) {
                ws.selected_weights[pos] = ws.selected_weights[pos - 1u];
                ws.selected_indices[pos] = ws.selected_indices[pos - 1u];
                --pos;
            }
            ws.selected_weights[pos] = p;
            ws.selected_indices[pos] = i;
        }

        if (weights.norm_topk_prob) {
            f32 wsum = 0.0f;
            for (u32 k = 0; k < weights.top_k; ++k) {
                wsum += ws.selected_weights[k];
            }
            if (wsum > 0.0f) {
                const f32 inv_wsum = 1.0f / wsum;
                for (u32 k = 0; k < weights.top_k; ++k) {
                    ws.selected_weights[k] *= inv_wsum;
                }
            }
        }
        if (ws.predictor != nullptr && ws.predictor->active()) {
            ws.predictor->observe(ws.layer_idx, ws.selected_indices.data(), ws.selected_weights.data(), weights.top_k);
        }
    }

    if (ws.profile_timing) {
        ws.router_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
    }

    const u64 gate_row_bytes = moe_ggml_row_bytes(weights.gate_exps_type, weights.hidden_size);
    const u64 up_row_bytes = moe_ggml_row_bytes(weights.up_exps_type, weights.hidden_size);
    const u64 down_row_bytes = moe_ggml_row_bytes(weights.down_exps_type, weights.moe_intermediate_size);

    const u64 gate_stride = resolve_expert_stride(
        weights.gate_expert_stride_bytes, weights.gate_exps_type, weights.moe_intermediate_size, weights.hidden_size);
    const u64 up_stride = resolve_expert_stride(
        weights.up_expert_stride_bytes, weights.up_exps_type, weights.moe_intermediate_size, weights.hidden_size);
    const u64 down_stride = resolve_expert_stride(
        weights.down_expert_stride_bytes, weights.down_exps_type, weights.hidden_size, weights.moe_intermediate_size);

    if (ws.expert_cache != nullptr && ws.expert_cache->enabled()) {
        const u64 gen = ws.expert_cache->generation_id();
        for (u32 k = 0; k < weights.top_k; ++k) {
            const u32 eid = ws.selected_indices[k];
            ws.cached_experts[k] = ws.expert_cache->lookup_or_admit(
                ws.layer_idx, eid,
                weights.gate_exps_data + static_cast<u64>(eid) * gate_stride, gate_stride,
                weights.up_exps_data + static_cast<u64>(eid) * up_stride, up_stride,
                weights.down_exps_data + static_cast<u64>(eid) * down_stride, down_stride,
                ws.is_speculative, gen);
        }
    } else {
        for (u32 k = 0; k < weights.top_k; ++k) {
            const u32 eid = ws.selected_indices[k];
            ws.cached_experts[k].gate_ptr = weights.gate_exps_data + static_cast<u64>(eid) * gate_stride;
            ws.cached_experts[k].up_ptr   = weights.up_exps_data + static_cast<u64>(eid) * up_stride;
            ws.cached_experts[k].down_ptr = weights.down_exps_data + static_cast<u64>(eid) * down_stride;
            ws.cached_experts[k].hit = false;
        }
    }

    if (gate_row_bytes == 0 || up_row_bytes == 0 || down_row_bytes == 0 ||
        gate_stride == 0 || up_stride == 0 || down_stride == 0) {
        return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer: invalid row/expert stride");
    }

    const bool use_q4k_in =
        ((weights.gate_exps_type == cpu::kGGMLTypeQ4_K || weights.up_exps_type == cpu::kGGMLTypeQ4_K) &&
         (weights.hidden_size % cpu::kQK_K == 0));
    const bool use_q4k_down =
        (weights.down_exps_type == cpu::kGGMLTypeQ4_K &&
         (weights.moe_intermediate_size % cpu::kQK_K == 0));

    const auto t_b10 = ws.profile_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (use_q4k_in) {
        quantize_row_q8k(input, ws.q8k_input_blocks.data(), weights.hidden_size);
        ++ws.q4k_fast_dispatches;
    }

    // 2. Barrier 1: Routed Gate + Up + SwiGLU
    const u64 moe_inter = weights.moe_intermediate_size;
    const u64 hidden = weights.hidden_size;
    const bool moe_rowstream = is_moe_rowstream_c067_enabled();
    const bool fast_q4k_gu = use_q4k_in &&
        weights.gate_exps_type == cpu::kGGMLTypeQ4_K &&
        weights.up_exps_type == cpu::kGGMLTypeQ4_K;

    if (moe_rowstream && fast_q4k_gu) {
        const LocalBlockQ8K* q8_in = ws.q8k_input_blocks.data();
        pool.parallel_for_range(0, static_cast<u64>(weights.top_k) * moe_inter, [&](u64 r_begin, u64 r_end) {
            u64 cur = r_begin;
            while (cur < r_end) {
                const u64 k = cur / moe_inter;
                const u64 k_end = (std::min)(r_end, (k + 1u) * moe_inter);
                const u8* exp_gate_base = ws.cached_experts[k].gate_ptr;
                const u8* exp_up_base   = ws.cached_experts[k].up_ptr;
                f32* act_base = ws.routed_act_buf.data() + k * moe_inter;
                for (u64 idx = cur; idx < k_end; ++idx) {
                    const u64 r = idx - k * moe_inter;
                    const f32 g = dot_q4k_q8k_avx2(exp_gate_base + r * gate_row_bytes, q8_in, hidden);
                    const f32 u = dot_q4k_q8k_avx2(exp_up_base + r * up_row_bytes, q8_in, hidden);
                    act_base[r] = silu_scalar(g) * u;
                }
                cur = k_end;
            }
        });
    } else if (fast_q4k_gu && !moe_rowstream && (moe_inter % 4u == 0)) {
        const u64 inter_groups = moe_inter / 4u;
        const LocalBlockQ8K* q8_in = ws.q8k_input_blocks.data();
        pool.parallel_for_range(0, static_cast<u64>(weights.top_k) * inter_groups, [&](u64 g_begin, u64 g_end) {
            u64 cur = g_begin;
            while (cur < g_end) {
                const u64 k = cur / inter_groups;
                const u64 k_end = (std::min)(g_end, (k + 1u) * inter_groups);
                const u8* exp_gate_base = ws.cached_experts[k].gate_ptr;
                const u8* exp_up_base   = ws.cached_experts[k].up_ptr;

                // Stream contiguous gate rows first, then contiguous up rows to avoid 150MB ping-ponging.
                for (u64 gidx = cur; gidx < k_end; ++gidx) {
                    const u64 r = (gidx % inter_groups) * 4u;
                    if (gidx + 1u < k_end) {
                        const u8* ahead = exp_gate_base + (r + 4u) * gate_row_bytes;
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * gate_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * gate_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * gate_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * gate_row_bytes), _MM_HINT_T0);
                    }
                    const u8* g_base = exp_gate_base + r * gate_row_bytes;
                    f32 gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
                    dot_q4k_q8k_4rows_avx2(g_base, g_base + gate_row_bytes, g_base + 2u * gate_row_bytes, g_base + 3u * gate_row_bytes, q8_in, hidden, gv0, gv1, gv2, gv3);
                    f32* dst = ws.routed_act_buf.data() + k * moe_inter + r;
                    dst[0] = silu_scalar(gv0);
                    dst[1] = silu_scalar(gv1);
                    dst[2] = silu_scalar(gv2);
                    dst[3] = silu_scalar(gv3);
                }
                for (u64 gidx = cur; gidx < k_end; ++gidx) {
                    const u64 r = (gidx % inter_groups) * 4u;
                    if (gidx + 1u < k_end) {
                        const u8* ahead = exp_up_base + (r + 4u) * up_row_bytes;
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * up_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * up_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * up_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * up_row_bytes), _MM_HINT_T0);
                    }
                    const u8* u_base = exp_up_base + r * up_row_bytes;
                    f32 uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
                    dot_q4k_q8k_4rows_avx2(u_base, u_base + up_row_bytes, u_base + 2u * up_row_bytes, u_base + 3u * up_row_bytes, q8_in, hidden, uv0, uv1, uv2, uv3);
                    f32* dst = ws.routed_act_buf.data() + k * moe_inter + r;
                    dst[0] *= uv0;
                    dst[1] *= uv1;
                    dst[2] *= uv2;
                    dst[3] *= uv3;
                }
                cur = k_end;
            }
        });
    } else {
        const u64 total_inter = static_cast<u64>(weights.top_k) * moe_inter;
        pool.parallel_for(0, total_inter, [&](u64 idx) {
            const u64 k = idx / moe_inter;
            const u64 r = idx % moe_inter;
            const u32 expert_idx = ws.selected_indices[k];

            const u8* gate_row = weights.gate_exps_data + static_cast<u64>(expert_idx) * gate_stride + r * gate_row_bytes;
            const u8* up_row   = weights.up_exps_data + static_cast<u64>(expert_idx) * up_stride + r * up_row_bytes;

            const f32 g = (use_q4k_in && weights.gate_exps_type == cpu::kGGMLTypeQ4_K)
                ? dot_q4k_q8k_avx2(gate_row, ws.q8k_input_blocks.data(), hidden)
                : dot_quant_row_avx2(weights.gate_exps_type, gate_row, input, hidden);

            const f32 u = (use_q4k_in && weights.up_exps_type == cpu::kGGMLTypeQ4_K)
                ? dot_q4k_q8k_avx2(up_row, ws.q8k_input_blocks.data(), hidden)
                : dot_quant_row_avx2(weights.up_exps_type, up_row, input, hidden);

            ws.routed_act_buf[idx] = silu_scalar(g) * u;
        });
    }

    if (ws.profile_timing) {
        ws.routed_b1_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_b10).count();
    }

    const auto t_b20 = ws.profile_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const u64 act_blocks_per_exp = moe_inter / cpu::kQK_K;
    if (use_q4k_down) {
        for (u32 k = 0; k < weights.top_k; ++k) {
            quantize_row_q8k(
                ws.routed_act_buf.data() + static_cast<u64>(k) * moe_inter,
                ws.q8k_act_blocks.data() + static_cast<u64>(k) * act_blocks_per_exp,
                moe_inter);
        }
    }

    // 3. Barrier 2: Routed Down + Weighted Aggregation
    if (moe_rowstream && use_q4k_down) {
        pool.parallel_for_range(0, hidden, [&](u64 r_begin, u64 r_end) {
            for (u32 k = 0; k < weights.top_k; ++k) {
                const u8* exp_down_base = ws.cached_experts[k].down_ptr;
                const LocalBlockQ8K* q8_act = ws.q8k_act_blocks.data() + static_cast<u64>(k) * act_blocks_per_exp;
                const f32 wk = ws.selected_weights[k];
                if (k == 0u) {
                    for (u64 r = r_begin; r < r_end; ++r) {
                        const f32 d_val = dot_q4k_q8k_avx2(exp_down_base + r * down_row_bytes, q8_act, moe_inter);
                        output[r] = wk * d_val;
                    }
                } else {
                    for (u64 r = r_begin; r < r_end; ++r) {
                        const f32 d_val = dot_q4k_q8k_avx2(exp_down_base + r * down_row_bytes, q8_act, moe_inter);
                        output[r] += wk * d_val;
                    }
                }
            }
        });
    } else if (use_q4k_down && (hidden % 4u == 0)) {
        const u64 hidden_groups = hidden / 4u;
        pool.parallel_for_range(0, hidden_groups, [&](u64 hg_begin, u64 hg_end) {
            for (u32 k = 0; k < weights.top_k; ++k) {
                const u8* exp_down_base = ws.cached_experts[k].down_ptr;
                const LocalBlockQ8K* q8_act = ws.q8k_act_blocks.data() + static_cast<u64>(k) * act_blocks_per_exp;
                const f32 wk = ws.selected_weights[k];

                for (u64 hg = hg_begin; hg < hg_end; ++hg) {
                    const u64 r = hg * 4u;
                    if (hg + 1u < hg_end) {
                        const u8* ahead_base = exp_down_base + (r + 4u) * down_row_bytes;
                        _mm_prefetch(reinterpret_cast<const char*>(ahead_base + 0u * down_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead_base + 1u * down_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead_base + 2u * down_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(ahead_base + 3u * down_row_bytes), _MM_HINT_T0);
                    }
                    const u8* d_base = exp_down_base + r * down_row_bytes;
                    f32 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    dot_q4k_q8k_4rows_avx2(d_base, d_base + down_row_bytes, d_base + 2u * down_row_bytes, d_base + 3u * down_row_bytes, q8_act, moe_inter, d0, d1, d2, d3);
                    if (k == 0u) {
                        output[r + 0u] = wk * d0;
                        output[r + 1u] = wk * d1;
                        output[r + 2u] = wk * d2;
                        output[r + 3u] = wk * d3;
                    } else {
                        output[r + 0u] += wk * d0;
                        output[r + 1u] += wk * d1;
                        output[r + 2u] += wk * d2;
                        output[r + 3u] += wk * d3;
                    }
                }
            }
        });
    } else {
        pool.parallel_for(0, hidden, [&](u64 r) {
            f32 acc = 0.0f;
            for (u32 k = 0; k < weights.top_k; ++k) {
                const u32 expert_idx = ws.selected_indices[k];
                const u8* down_row = weights.down_exps_data + static_cast<u64>(expert_idx) * down_stride + r * down_row_bytes;
                const f32 d_val = use_q4k_down
                    ? dot_q4k_q8k_avx2(down_row, ws.q8k_act_blocks.data() + static_cast<u64>(k) * act_blocks_per_exp, moe_inter)
                    : dot_quant_row_avx2(weights.down_exps_type, down_row, ws.routed_act_buf.data() + static_cast<u64>(k) * moe_inter, moe_inter);
                acc += ws.selected_weights[k] * d_val;
            }
            output[r] = acc;
        });
    }

    if (ws.profile_timing) {
        ws.routed_b2_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_b20).count();
    }

    // 4. Optional Shared Expert (4-row tiled Q8_0 fast path with prefetch)
    const auto t_sh0 = ws.profile_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (weights.shared_gate_data != nullptr &&
        weights.shared_up_data != nullptr &&
        weights.shared_down_data != nullptr &&
        weights.shared_intermediate_size > 0) {
        if (!is_supported_moe_type(weights.shared_gate_type) ||
            !is_supported_moe_type(weights.shared_up_type) ||
            !is_supported_moe_type(weights.shared_down_type)) {
            return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer: unsupported shared expert tensor type");
        }

        f32 shared_scale = 1.0f;
        if (weights.shared_out_gate_data != nullptr) {
            if (!is_supported_moe_type(weights.shared_out_gate_type)) {
                return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer: unsupported shared gate type");
            }
            const f32 gate_logit = dot_quant_row_avx2(
                weights.shared_out_gate_type, weights.shared_out_gate_data, input, hidden);
            shared_scale = 1.0f / (1.0f + std::exp(-gate_logit));
        }

        if (shared_launched_on_gpu) {
            Status fst = ws.cuda_backend->shared_expert_finish(ws.shared_gpu_out.data(), static_cast<u32>(hidden));
            if (!fst.is_ok()) return fst;
            for (u64 r = 0; r < hidden; ++r) {
                output[r] += shared_scale * ws.shared_gpu_out[r];
            }
        } else {
            const u64 sh_inter = weights.shared_intermediate_size;
            const u64 sh_gate_row_bytes = moe_ggml_row_bytes(weights.shared_gate_type, hidden);
            const u64 sh_up_row_bytes   = moe_ggml_row_bytes(weights.shared_up_type, hidden);
            const u64 sh_down_row_bytes = moe_ggml_row_bytes(weights.shared_down_type, sh_inter);

            if (weights.shared_gate_type == cpu::kGGMLTypeQ8_0 &&
                weights.shared_up_type == cpu::kGGMLTypeQ8_0 &&
                (hidden % cpu::kQK8_0 == 0) &&
                (sh_inter % 4u == 0)) {
                pool.parallel_for(0, sh_inter / 4u, [&](u64 g) {
                    const u64 r = g * 4u;
                    const u8* gb = weights.shared_gate_data + r * sh_gate_row_bytes;
                    const u8* ub = weights.shared_up_data + r * sh_up_row_bytes;
                    f32 g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                    f32 u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    dot_q8_0_f32_4rows_local(gb, gb + sh_gate_row_bytes, gb + 2u * sh_gate_row_bytes, gb + 3u * sh_gate_row_bytes, input, hidden, g0, g1, g2, g3);
                    dot_q8_0_f32_4rows_local(ub, ub + sh_up_row_bytes, ub + 2u * sh_up_row_bytes, ub + 3u * sh_up_row_bytes, input, hidden, u0, u1, u2, u3);
                    ws.shared_act_buf[r + 0u] = silu_scalar(g0) * u0;
                    ws.shared_act_buf[r + 1u] = silu_scalar(g1) * u1;
                    ws.shared_act_buf[r + 2u] = silu_scalar(g2) * u2;
                    ws.shared_act_buf[r + 3u] = silu_scalar(g3) * u3;
                });
            } else {
                pool.parallel_for(0, sh_inter, [&](u64 r) {
                    const f32 g = dot_quant_row_avx2(weights.shared_gate_type, weights.shared_gate_data + r * sh_gate_row_bytes, input, hidden);
                    const f32 u = dot_quant_row_avx2(weights.shared_up_type, weights.shared_up_data + r * sh_up_row_bytes, input, hidden);
                    ws.shared_act_buf[r] = silu_scalar(g) * u;
                });
            }

            if (weights.shared_down_type == cpu::kGGMLTypeQ8_0 &&
                (sh_inter % cpu::kQK8_0 == 0) &&
                (hidden % 4u == 0)) {
                pool.parallel_for(0, hidden / 4u, [&](u64 g) {
                    const u64 r = g * 4u;
                    const u8* db = weights.shared_down_data + r * sh_down_row_bytes;
                    f32 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    dot_q8_0_f32_4rows_local(db, db + sh_down_row_bytes, db + 2u * sh_down_row_bytes, db + 3u * sh_down_row_bytes, ws.shared_act_buf.data(), sh_inter, d0, d1, d2, d3);
                    output[r + 0u] += shared_scale * d0;
                    output[r + 1u] += shared_scale * d1;
                    output[r + 2u] += shared_scale * d2;
                    output[r + 3u] += shared_scale * d3;
                });
            } else {
                pool.parallel_for(0, hidden, [&](u64 r) {
                    const f32 d_val = dot_quant_row_avx2(
                        weights.shared_down_type,
                        weights.shared_down_data + r * sh_down_row_bytes,
                        ws.shared_act_buf.data(),
                        sh_inter);
                    output[r] += shared_scale * d_val;
                });
            }
        }
    }
    if (ws.profile_timing) {
        ws.shared_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();
    }

    return Status::ok();
}

Status run_moe_layer(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input,
    f32* output,
    MoeWorkspace* workspace) {
    if (workspace != nullptr) {
        return run_moe_layer(pool, weights, input, output, *workspace);
    }
    thread_local MoeWorkspace tl_ws;
    return run_moe_layer(pool, weights, input, output, tl_ws);
}

static Status run_moe_layer_batch_reference(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input_batch,
    f32* output_batch,
    u32 batch_m,
    MoeWorkspace& ws) {
    if (batch_m == 0) {
        return Status::ok();
    }
    if (batch_m == 1) {
        return run_moe_layer(pool, weights, input_batch, output_batch, ws);
    }
    if (input_batch == nullptr || output_batch == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer_batch: null input/output");
    }
    if (weights.router_weight == nullptr ||
        weights.gate_exps_data == nullptr ||
        weights.up_exps_data == nullptr ||
        weights.down_exps_data == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer_batch: missing required weight pointers");
    }
    if (weights.hidden_size == 0 || weights.moe_intermediate_size == 0 ||
        weights.num_experts == 0 || weights.top_k == 0 || weights.top_k > weights.num_experts) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer_batch: invalid layer dimensions");
    }
    if (!is_supported_moe_type(weights.gate_exps_type) ||
        !is_supported_moe_type(weights.up_exps_type) ||
        !is_supported_moe_type(weights.down_exps_type)) {
        return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer_batch: unsupported expert tensor type");
    }

    const u64 hidden = weights.hidden_size;
    const u64 moe_inter = weights.moe_intermediate_size;
    const u64 num_experts = weights.num_experts;
    const u32 top_k = weights.top_k;
    const u64 sh_inter = weights.shared_intermediate_size;

    ws.ensure_batch(batch_m, weights.num_experts, top_k, weights.hidden_size, weights.moe_intermediate_size, weights.shared_intermediate_size);
    ws.total_dispatches += batch_m;

    // 1. Batched Router GEMM (reads router weights ONCE for all batch_m tokens)
    const auto t_r0 = ws.profile_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    Status st = cpu::gemm_quant_avx2(
        pool,
        weights.router_ggml_type,
        weights.router_weight,
        input_batch,
        ws.batch_router_logits.data(),
        batch_m,
        num_experts,
        hidden);
    if (!st.is_ok()) {
        return st;
    }

    ws.batch_assignments.clear();
    for (u32 m = 0; m < batch_m; ++m) {
        f32* logits = ws.batch_router_logits.data() + static_cast<u64>(m) * num_experts;
        u32* sel_idx = ws.batch_selected_indices.data() + static_cast<u64>(m) * top_k;
        f32* sel_w = ws.batch_selected_weights.data() + static_cast<u64>(m) * top_k;

        for (u32 k = 0; k < top_k; ++k) {
            sel_w[k] = -1e30f;
            sel_idx[k] = 0;
        }
        if (weights.norm_topk_prob) {
            // Mathematically exact: top-K of softmax(x) == top-K of x, and norm cancels partition sum.
            for (u32 i = 0; i < weights.num_experts; ++i) {
                const f32 p = logits[i];
                if (p <= sel_w[top_k - 1u]) {
                    continue;
                }
                u32 pos = top_k - 1u;
                while (pos > 0 && p > sel_w[pos - 1u]) {
                    sel_w[pos] = sel_w[pos - 1u];
                    sel_idx[pos] = sel_idx[pos - 1u];
                    --pos;
                }
                sel_w[pos] = p;
                sel_idx[pos] = i;
            }
            const f32 max_k = sel_w[0];
            f32 wsum = 0.0f;
            for (u32 k = 0; k < top_k; ++k) {
                const f32 e = std::exp(sel_w[k] - max_k);
                sel_w[k] = e;
                wsum += e;
            }
            if (wsum > 0.0f) {
                const f32 inv_wsum = 1.0f / wsum;
                for (u32 k = 0; k < top_k; ++k) {
                    sel_w[k] *= inv_wsum;
                }
            }
        } else {
            f32 max_logit = logits[0];
            for (u64 i = 1; i < num_experts; ++i) {
                if (logits[i] > max_logit) {
                    max_logit = logits[i];
                }
            }
            f32 sum_exp = 0.0f;
            for (u64 i = 0; i < num_experts; ++i) {
                const f32 e = std::exp(logits[i] - max_logit);
                logits[i] = e;
                sum_exp += e;
            }
            const f32 inv_sum_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            for (u64 i = 0; i < num_experts; ++i) {
                logits[i] *= inv_sum_exp;
            }
            for (u32 i = 0; i < weights.num_experts; ++i) {
                const f32 p = logits[i];
                if (p <= sel_w[top_k - 1u]) {
                    continue;
                }
                u32 pos = top_k - 1u;
                while (pos > 0 && p > sel_w[pos - 1u]) {
                    sel_w[pos] = sel_w[pos - 1u];
                    sel_idx[pos] = sel_idx[pos - 1u];
                    --pos;
                }
                sel_w[pos] = p;
                sel_idx[pos] = i;
            }
        }
        const f32 tau_skip = moe_tau_skip_c061();
        if (tau_skip > 0.0f && sel_w[0] > 0.0f) {
            const f32 thresh = tau_skip * sel_w[0];
            f32 keep_sum = sel_w[0];
            bool any_skipped = false;
            for (u32 k = 1u; k < top_k; ++k) {
                if (sel_w[k] < thresh) {
                    sel_w[k] = 0.0f;
                    any_skipped = true;
                } else {
                    keep_sum += sel_w[k];
                }
            }
            if (any_skipped && keep_sum > 0.0f) {
                const f32 inv_k = 1.0f / keep_sum;
                for (u32 k = 0; k < top_k; ++k) {
                    sel_w[k] *= inv_k;
                }
            }
        }

        for (u32 k = 0; k < top_k; ++k) {
            ws.batch_assignments.push_back({sel_idx[k], m, sel_w[k]});
        }
    }

    // Group assignments by unique expert_idx so each active expert is streamed ONCE per batch.
    std::sort(
        ws.batch_assignments.begin(),
        ws.batch_assignments.end(),
        [](const MoeWorkspace::ExpertTokenAssignment& a, const MoeWorkspace::ExpertTokenAssignment& b) {
            if (a.expert_idx != b.expert_idx) {
                return a.expert_idx < b.expert_idx;
            }
            return a.token_idx < b.token_idx;
        });

    ws.batch_unique_experts.clear();
    const u32 total_assign = static_cast<u32>(ws.batch_assignments.size());
    for (u32 i = 0; i < total_assign;) {
        const u32 exp_id = ws.batch_assignments[i].expert_idx;
        u32 j = i + 1u;
        while (j < total_assign && ws.batch_assignments[j].expert_idx == exp_id) {
            ++j;
        }
        ws.batch_unique_experts.push_back({exp_id, i, j - i});
        i = j;
    }

    if (ws.predictor != nullptr && ws.predictor->active()) {
        ws.predictor->observe_verify_union(ws.layer_idx, static_cast<u32>(ws.batch_unique_experts.size()), total_assign);
    }

    record_expert_hist_c052(ws.layer_idx, weights.num_experts, ws.batch_selected_indices.data(), total_assign);

    if (ws.profile_timing) {
        ws.router_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_r0).count();
    }

    // Zero output_batch before routed expert accumulation.
    std::memset(output_batch, 0, static_cast<u64>(batch_m) * hidden * sizeof(f32));

    const u64 gate_row_bytes = moe_ggml_row_bytes(weights.gate_exps_type, hidden);
    const u64 up_row_bytes = moe_ggml_row_bytes(weights.up_exps_type, hidden);
    const u64 down_row_bytes = moe_ggml_row_bytes(weights.down_exps_type, moe_inter);
    const u64 gate_stride = resolve_expert_stride(weights.gate_expert_stride_bytes, weights.gate_exps_type, moe_inter, hidden);
    const u64 up_stride = resolve_expert_stride(weights.up_expert_stride_bytes, weights.up_exps_type, moe_inter, hidden);
    const u64 down_stride = resolve_expert_stride(weights.down_expert_stride_bytes, weights.down_exps_type, hidden, moe_inter);

    const bool use_q4k_in =
        (weights.gate_exps_type == cpu::kGGMLTypeQ4_K &&
         weights.up_exps_type == cpu::kGGMLTypeQ4_K &&
         (hidden % cpu::kQK_K == 0));
    const bool use_q4k_down =
        (weights.down_exps_type == cpu::kGGMLTypeQ4_K &&
         (moe_inter % cpu::kQK_K == 0));

    const u64 in_blocks = hidden / cpu::kQK_K;
    const u64 act_blocks = moe_inter / cpu::kQK_K;

    if (use_q4k_in) {
        for (u32 m = 0; m < batch_m; ++m) {
            quantize_row_q8k(
                input_batch + static_cast<u64>(m) * hidden,
                ws.batch_q8k_inputs.data() + static_cast<u64>(m) * in_blocks,
                hidden);
        }
        ws.q4k_fast_dispatches += batch_m;
    }

    // 2. Deduplicated Batched Routed Experts (each unique expert read ONCE across all tokens selecting it)
    const auto t_b10 = ws.profile_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (const auto& grp : ws.batch_unique_experts) {
        const u32 exp_id = grp.expert_idx;
        const u32 off = grp.offset;
        const u32 cnt = grp.count;

        const u8* exp_gate_base = weights.gate_exps_data + static_cast<u64>(exp_id) * gate_stride;
        const u8* exp_up_base = weights.up_exps_data + static_cast<u64>(exp_id) * up_stride;
        const u8* exp_down_base = weights.down_exps_data + static_cast<u64>(exp_id) * down_stride;

        // 2a. Gate + Up + SwiGLU for expert exp_id across cnt tokens (tiles of up to 4 tokens)
        pool.parallel_for(0, moe_inter, [&](u64 r) {
            const u8* gate_row = exp_gate_base + r * gate_row_bytes;
            const u8* up_row = exp_up_base + r * up_row_bytes;

            for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                const u32 tc = (std::min)(4u, cnt - t0);
                if (use_q4k_in) {
                    const LocalBlockQ8K* y_ptrs[4]{};
                    for (u32 t = 0; t < tc; ++t) {
                        const u32 m = ws.batch_assignments[off + t0 + t].token_idx;
                        y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(m) * in_blocks;
                    }
                    f32 gv[4]{}, uv[4]{};
                    dot_q4k_q8k_m_tokens_avx2(gate_row, y_ptrs, tc, hidden, gv);
                    dot_q4k_q8k_m_tokens_avx2(up_row, y_ptrs, tc, hidden, uv);
                    for (u32 t = 0; t < tc; ++t) {
                        ws.batch_routed_act[static_cast<u64>(off + t0 + t) * moe_inter + r] = silu_scalar(gv[t]) * uv[t];
                    }
                } else {
                    for (u32 t = 0; t < tc; ++t) {
                        const u32 m = ws.batch_assignments[off + t0 + t].token_idx;
                        const f32* xm = input_batch + static_cast<u64>(m) * hidden;
                        const f32 g = dot_quant_row_avx2(weights.gate_exps_type, gate_row, xm, hidden);
                        const f32 u = dot_quant_row_avx2(weights.up_exps_type, up_row, xm, hidden);
                        ws.batch_routed_act[static_cast<u64>(off + t0 + t) * moe_inter + r] = silu_scalar(g) * u;
                    }
                }
            }
        });

        // Quantize this expert's activations once if Q4_K down
        if (use_q4k_down) {
            for (u32 t = 0; t < cnt; ++t) {
                quantize_row_q8k(
                    ws.batch_routed_act.data() + static_cast<u64>(off + t) * moe_inter,
                    ws.batch_q8k_acts.data() + static_cast<u64>(off + t) * act_blocks,
                    moe_inter);
            }
        }

        // 2b. Down + Weighted Accumulation for expert exp_id across cnt tokens (row-partitioned, zero data race)
        pool.parallel_for(0, hidden, [&](u64 r) {
            const u8* down_row = exp_down_base + r * down_row_bytes;

            for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                const u32 tc = (std::min)(4u, cnt - t0);
                if (use_q4k_down) {
                    const LocalBlockQ8K* y_ptrs[4]{};
                    for (u32 t = 0; t < tc; ++t) {
                        y_ptrs[t] = ws.batch_q8k_acts.data() + static_cast<u64>(off + t0 + t) * act_blocks;
                    }
                    f32 dv[4]{};
                    dot_q4k_q8k_m_tokens_avx2(down_row, y_ptrs, tc, moe_inter, dv);
                    for (u32 t = 0; t < tc; ++t) {
                        const auto& asg = ws.batch_assignments[off + t0 + t];
                        output_batch[static_cast<u64>(asg.token_idx) * hidden + r] += asg.weight * dv[t];
                    }
                } else {
                    for (u32 t = 0; t < tc; ++t) {
                        const auto& asg = ws.batch_assignments[off + t0 + t];
                        const f32* act_ptr = ws.batch_routed_act.data() + static_cast<u64>(off + t0 + t) * moe_inter;
                        const f32 d_val = dot_quant_row_avx2(weights.down_exps_type, down_row, act_ptr, moe_inter);
                        output_batch[static_cast<u64>(asg.token_idx) * hidden + r] += asg.weight * d_val;
                    }
                }
            }
        });
    }

    if (ws.profile_timing) {
        ws.routed_b1_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_b10).count();
    }

    // 3. Batched Shared Expert (reads shared expert weights ONCE for all batch_m tokens)
    const auto t_sh0 = ws.profile_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (weights.shared_gate_data != nullptr &&
        weights.shared_up_data != nullptr &&
        weights.shared_down_data != nullptr &&
        sh_inter > 0) {
        if (!is_supported_moe_type(weights.shared_gate_type) ||
            !is_supported_moe_type(weights.shared_up_type) ||
            !is_supported_moe_type(weights.shared_down_type)) {
            return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer_batch: unsupported shared expert tensor type");
        }

        st = cpu::gemm_quant_avx2(pool, weights.shared_gate_type, weights.shared_gate_data, input_batch, ws.batch_shared_gate.data(), batch_m, sh_inter, hidden);
        if (!st.is_ok()) return st;
        st = cpu::gemm_quant_avx2(pool, weights.shared_up_type, weights.shared_up_data, input_batch, ws.batch_shared_up.data(), batch_m, sh_inter, hidden);
        if (!st.is_ok()) return st;

        const u64 sh_total = static_cast<u64>(batch_m) * sh_inter;
        for (u64 i = 0; i < sh_total; ++i) {
            ws.batch_shared_act[i] = silu_scalar(ws.batch_shared_gate[i]) * ws.batch_shared_up[i];
        }

        st = cpu::gemm_quant_avx2(pool, weights.shared_down_type, weights.shared_down_data, ws.batch_shared_act.data(), ws.batch_shared_out.data(), batch_m, hidden, sh_inter);
        if (!st.is_ok()) return st;

        if (weights.shared_out_gate_data != nullptr) {
            if (!is_supported_moe_type(weights.shared_out_gate_type)) {
                return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer_batch: unsupported shared gate type");
            }
            st = cpu::gemm_quant_avx2(pool, weights.shared_out_gate_type, weights.shared_out_gate_data, input_batch, ws.batch_shared_scale.data(), batch_m, 1, hidden);
            if (!st.is_ok()) return st;
            for (u32 m = 0; m < batch_m; ++m) {
                ws.batch_shared_scale[m] = 1.0f / (1.0f + std::exp(-ws.batch_shared_scale[m]));
            }
        } else {
            for (u32 m = 0; m < batch_m; ++m) {
                ws.batch_shared_scale[m] = 1.0f;
            }
        }

        for (u32 m = 0; m < batch_m; ++m) {
            const f32 sc = ws.batch_shared_scale[m];
            const f32* src = ws.batch_shared_out.data() + static_cast<u64>(m) * hidden;
            f32* dst = output_batch + static_cast<u64>(m) * hidden;
            for (u64 r = 0; r < hidden; ++r) {
                dst[r] += sc * src[r];
            }
        }
    }
    if (ws.profile_timing) {
        ws.shared_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();
    }

    return Status::ok();
}

Status run_moe_layer_batch(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input_batch,
    f32* output_batch,
    u32 batch_m,
    MoeWorkspace& ws) {
    if (ws.backend == MoeBackend::Reference) {
        return run_moe_layer_batch_reference(pool, weights, input_batch, output_batch, batch_m, ws);
    }

    if (batch_m == 0) {
        return Status::ok();
    }
    if (batch_m == 1) {
        return run_moe_layer(pool, weights, input_batch, output_batch, ws);
    }

    // Campaign 062/071: Launch M=2..256 shared expert asynchronously on GPU BEFORE router + routed experts.
    const bool prof_moe_c069 = moe_profile_c069_enabled();
    const auto tp_launch0 = prof_moe_c069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool shared_gpu_launched = false;
    void* shared_done_ev = nullptr;
    if (is_gpu_shared_c062_enabled() && batch_m <= 256u &&
        ws.cuda_backend != nullptr && ws.cuda_backend->is_available() &&
        weights.shared_gate_vram.valid() && weights.shared_up_vram.valid() && weights.shared_down_vram.valid() &&
        weights.shared_gate_type == cpu::kGGMLTypeQ8_0 &&
        weights.shared_up_type == cpu::kGGMLTypeQ8_0 &&
        weights.shared_down_type == cpu::kGGMLTypeQ8_0 &&
        weights.shared_intermediate_size > 0) {
        const size_t need = static_cast<size_t>(batch_m) * weights.hidden_size;
        if (ws.shared_gpu_out.size() < need) {
            ws.shared_gpu_out.resize(need);
        }
        Status sst = ws.cuda_backend->shared_expert_batch_async(
            weights.shared_gate_vram, weights.shared_gate_type,
            weights.shared_up_vram, weights.shared_up_type,
            weights.shared_down_vram, weights.shared_down_type,
            input_batch, batch_m, weights.hidden_size, weights.shared_intermediate_size);
        if (sst.is_ok()) {
            shared_gpu_launched = true;
            shared_done_ev = ws.cuda_backend->record_shared_event();
        }
    }
    if (prof_moe_c069 && shared_gpu_launched) {
        moe_prof_state().launch_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - tp_launch0).count();
    }
    if (input_batch == nullptr || output_batch == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer_batch: null input/output");
    }
    if (weights.router_weight == nullptr ||
        weights.gate_exps_data == nullptr ||
        weights.up_exps_data == nullptr ||
        weights.down_exps_data == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer_batch: missing required weight pointers");
    }
    if (weights.hidden_size == 0 || weights.moe_intermediate_size == 0 ||
        weights.num_experts == 0 || weights.top_k == 0 || weights.top_k > weights.num_experts) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer_batch: invalid layer dimensions");
    }
    if (!is_supported_moe_type(weights.gate_exps_type) ||
        !is_supported_moe_type(weights.up_exps_type) ||
        !is_supported_moe_type(weights.down_exps_type)) {
        return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer_batch: unsupported expert tensor type");
    }

    const u64 hidden = weights.hidden_size;
    const u64 moe_inter = weights.moe_intermediate_size;
    const u64 num_experts = weights.num_experts;
    const u32 top_k = weights.top_k;
    const u64 sh_inter = weights.shared_intermediate_size;
    const u32 num_threads = pool.num_threads();

    ws.ensure_batch(batch_m, weights.num_experts, top_k, weights.hidden_size, weights.moe_intermediate_size, weights.shared_intermediate_size, num_threads);
    ws.total_dispatches += batch_m;
    ws.batch_stats = MoeBatchStats{};

    const u64 gate_row_bytes = moe_ggml_row_bytes(weights.gate_exps_type, hidden);
    const u64 up_row_bytes = moe_ggml_row_bytes(weights.up_exps_type, hidden);
    const u64 down_row_bytes = moe_ggml_row_bytes(weights.down_exps_type, moe_inter);
    const u64 gate_stride = resolve_expert_stride(weights.gate_expert_stride_bytes, weights.gate_exps_type, moe_inter, hidden);
    const u64 up_stride = resolve_expert_stride(weights.up_expert_stride_bytes, weights.up_exps_type, moe_inter, hidden);
    const u64 down_stride = resolve_expert_stride(weights.down_expert_stride_bytes, weights.down_exps_type, hidden, moe_inter);

    const bool use_q4k_in =
        (weights.gate_exps_type == cpu::kGGMLTypeQ4_K &&
         weights.up_exps_type == cpu::kGGMLTypeQ4_K &&
         (hidden % cpu::kQK_K == 0));
    const bool use_q4k_down =
        (weights.down_exps_type == cpu::kGGMLTypeQ4_K &&
         (moe_inter % cpu::kQK_K == 0));

    const u64 in_blocks = hidden / cpu::kQK_K;
    const u64 act_blocks = moe_inter / cpu::kQK_K;

    // 1. Batched Router GEMM + Parallel Softmax/Top-K + Bucket Grouping + Q8_K Input Quantization
    const auto t_grp0 = std::chrono::steady_clock::now();
    Status st = cpu::gemm_quant_avx2(
        pool,
        weights.router_ggml_type,
        weights.router_weight,
        input_batch,
        ws.batch_router_logits.data(),
        batch_m,
        num_experts,
        hidden);
    if (!st.is_ok()) {
        return st;
    }

    auto process_token_routing = [&](u32 m) {
        f32* logits = ws.batch_router_logits.data() + static_cast<u64>(m) * num_experts;
        u32* sel_idx = ws.batch_selected_indices.data() + static_cast<u64>(m) * top_k;
        f32* sel_w = ws.batch_selected_weights.data() + static_cast<u64>(m) * top_k;

        for (u32 k = 0; k < top_k; ++k) {
            sel_w[k] = -1e30f;
            sel_idx[k] = 0;
        }
        if (weights.norm_topk_prob) {
            // Mathematically exact: top-K of softmax(x) == top-K of x, and norm cancels partition sum.
            for (u32 i = 0; i < weights.num_experts; ++i) {
                const f32 p = logits[i];
                if (p <= sel_w[top_k - 1u]) {
                    continue;
                }
                u32 pos = top_k - 1u;
                while (pos > 0 && p > sel_w[pos - 1u]) {
                    sel_w[pos] = sel_w[pos - 1u];
                    sel_idx[pos] = sel_idx[pos - 1u];
                    --pos;
                }
                sel_w[pos] = p;
                sel_idx[pos] = i;
            }
            const f32 max_k = sel_w[0];
            f32 wsum = 0.0f;
            for (u32 k = 0; k < top_k; ++k) {
                const f32 e = std::exp(sel_w[k] - max_k);
                sel_w[k] = e;
                wsum += e;
            }
            if (wsum > 0.0f) {
                const f32 inv_wsum = 1.0f / wsum;
                for (u32 k = 0; k < top_k; ++k) {
                    sel_w[k] *= inv_wsum;
                }
            }
        } else {
            f32 max_logit = logits[0];
            for (u64 i = 1; i < num_experts; ++i) {
                if (logits[i] > max_logit) {
                    max_logit = logits[i];
                }
            }
            f32 sum_exp = 0.0f;
            for (u64 i = 0; i < num_experts; ++i) {
                const f32 e = std::exp(logits[i] - max_logit);
                logits[i] = e;
                sum_exp += e;
            }
            const f32 inv_sum_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            for (u64 i = 0; i < num_experts; ++i) {
                logits[i] *= inv_sum_exp;
            }
            for (u32 i = 0; i < weights.num_experts; ++i) {
                const f32 p = logits[i];
                if (p <= sel_w[top_k - 1u]) {
                    continue;
                }
                u32 pos = top_k - 1u;
                while (pos > 0 && p > sel_w[pos - 1u]) {
                    sel_w[pos] = sel_w[pos - 1u];
                    sel_idx[pos] = sel_idx[pos - 1u];
                    --pos;
                }
                sel_w[pos] = p;
                sel_idx[pos] = i;
            }
        }
        const f32 tau_skip = moe_tau_skip_c061();
        if (tau_skip > 0.0f && sel_w[0] > 0.0f) {
            const f32 thresh = tau_skip * sel_w[0];
            f32 keep_sum = sel_w[0];
            bool any_skipped = false;
            for (u32 k = 1u; k < top_k; ++k) {
                if (sel_w[k] < thresh) {
                    sel_w[k] = 0.0f;
                    any_skipped = true;
                } else {
                    keep_sum += sel_w[k];
                }
            }
            if (any_skipped && keep_sum > 0.0f) {
                const f32 inv_k = 1.0f / keep_sum;
                for (u32 k = 0; k < top_k; ++k) {
                    sel_w[k] *= inv_k;
                }
            }
        }
    };

    const u32 grp_threads = (std::min)(batch_m, (std::min)(6u, num_threads));
    if (batch_m >= 2u && grp_threads > 1u) {
        pool.parallel_for(0, grp_threads, [&](u64 tid_u64) {
            const u32 tid = static_cast<u32>(tid_u64);
            const u32 m_beg = (batch_m * tid) / grp_threads;
            const u32 m_end = (batch_m * (tid + 1u)) / grp_threads;
            for (u32 m = m_beg; m < m_end; ++m) {
                process_token_routing(m);
                if (use_q4k_in) {
                    quantize_row_q8k(
                        input_batch + static_cast<u64>(m) * hidden,
                        ws.batch_q8k_inputs.data() + static_cast<u64>(m) * in_blocks,
                        hidden);
                }
            }
        });
    } else {
        for (u32 m = 0; m < batch_m; ++m) {
            process_token_routing(m);
            if (use_q4k_in) {
                quantize_row_q8k(
                    input_batch + static_cast<u64>(m) * hidden,
                    ws.batch_q8k_inputs.data() + static_cast<u64>(m) * in_blocks,
                    hidden);
            }
        }
    }

    // Zero-allocation bucket count/offset pass to group assignments by expert_idx
    const u32 total_assign = batch_m * top_k;
    ws.batch_assignments.resize(total_assign);
    std::fill(ws.batch_expert_counts.begin(), ws.batch_expert_counts.begin() + weights.num_experts, 0u);
    for (u32 i = 0; i < total_assign; ++i) {
        ++ws.batch_expert_counts[ws.batch_selected_indices[i]];
    }

    ws.batch_unique_experts.clear();
    u32 running_off = 0u;
    for (u32 e = 0; e < weights.num_experts; ++e) {
        const u32 c = ws.batch_expert_counts[e];
        ws.batch_expert_offsets[e] = running_off;
        if (c > 0u) {
            ws.batch_unique_experts.push_back({e, running_off, c});
            running_off += c;
        }
    }

    for (u32 m = 0; m < batch_m; ++m) {
        const u64 base = static_cast<u64>(m) * top_k;
        for (u32 k = 0; k < top_k; ++k) {
            const u32 e = ws.batch_selected_indices[base + k];
            const f32 w = ws.batch_selected_weights[base + k];
            const u32 pos = ws.batch_expert_offsets[e]++;
            ws.batch_assignments[pos] = {e, m, w};
        }
    }

    if (ws.predictor != nullptr && ws.predictor->active()) {
        ws.predictor->observe_verify_union(ws.layer_idx, static_cast<u32>(ws.batch_unique_experts.size()), total_assign);
    }

    record_expert_hist_c052(ws.layer_idx, weights.num_experts, ws.batch_selected_indices.data(), total_assign);

    if (use_q4k_in) {
        // quantize_row_q8k was fused into the routing pass above (saves 1 barrier/layer).
        ws.q4k_fast_dispatches += batch_m;
    }

    const f64 grouping_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_grp0).count();
    if (ws.profile_timing) {
        ws.router_ms += grouping_ms;
    }

    // 2. Routed Experts Execution
    const auto t_routed0 = std::chrono::steady_clock::now();
    const u64 U = ws.batch_unique_experts.size();
    const bool use_single_barrier = (U >= 12u && num_threads > 1u);
    bool gpu_offload_launched = false;
    const bool use_moe_split_exact = !is_moe_split_exact_disabled() && !is_moe_split_enabled();
    const bool use_moe_split =
        (U >= 1u && num_threads > 1u) &&
        (use_moe_split_exact || is_moe_split_enabled()) &&
        use_q4k_in &&
        use_q4k_down &&
        (batch_m <= 4u) &&
        (moe_inter % cpu::kQK_K == 0u) &&
        (hidden % 8u == 0u) &&
        ((hidden / 4u) % 4u == 0u);
    u64 barriers = 0u;

    if (use_moe_split) {
        bool has_multi = false;
        for (const auto& grp : ws.batch_unique_experts) {
            if (grp.count > 1u) {
                has_multi = true;
                break;
            }
        }
        if (has_multi) {
            std::sort(
                ws.batch_unique_experts.begin(),
                ws.batch_unique_experts.end(),
                [](const MoeWorkspace::UniqueExpertGroup& a, const MoeWorkspace::UniqueExpertGroup& b) {
                    if (a.count != b.count) {
                        return a.count > b.count;
                    }
                    return a.expert_idx < b.expert_idx;
                });
        }

        const u32 U_u32 = static_cast<u32>(U);
        if (use_moe_split_exact) {
            const u32 nt = static_cast<u32>(num_threads);
            const u32 num_buckets = batch_m * nt;
            std::fill(ws.batch_tid_offsets.begin(), ws.batch_tid_offsets.begin() + num_buckets + 1u, 0u);
            const bool use_snake = is_snake_lpt_enabled();
            auto idx_to_tid = [&](u32 idx) noexcept -> u32 {
                const u32 pass = idx / nt;
                const u32 base = pass * nt;
                const u32 slot = idx - base;
                const bool rev = use_snake && ((pass & 1u) != 0u || (base + nt > U_u32 && base > 0u));
                return rev ? (nt - 1u - slot) : slot;
            };
            for (u32 idx = 0u; idx < U_u32; ++idx) {
                const u32 tid = idx_to_tid(idx);
                const auto& grp = ws.batch_unique_experts[idx];
                for (u32 t = 0u; t < grp.count; ++t) {
                    const u32 m = ws.batch_assignments[grp.offset + t].token_idx;
                    ws.batch_tid_offsets[m * nt + tid + 1u] += 1u;
                }
            }
            for (u32 b = 1u; b <= num_buckets; ++b) {
                ws.batch_tid_offsets[b] += ws.batch_tid_offsets[b - 1u];
            }
            std::array<u32, 48> cur_off{};
            std::memcpy(cur_off.data(), ws.batch_tid_offsets.data(), num_buckets * sizeof(u32));
            for (u32 idx = 0u; idx < U_u32; ++idx) {
                const u32 tid = idx_to_tid(idx);
                const auto& grp = ws.batch_unique_experts[idx];
                for (u32 t = 0u; t < grp.count; ++t) {
                    const u32 pos = grp.offset + t;
                    const u32 m = ws.batch_assignments[pos].token_idx;
                    ws.batch_token_assign_pos[cur_off[m * nt + tid]++] = pos;
                }
            }
        } else {
            u32 tok_cnt[4]{};
            for (u32 pos = 0; pos < static_cast<u32>(total_assign); ++pos) {
                const u32 m = ws.batch_assignments[pos].token_idx;
                ws.batch_token_assign_pos[static_cast<u64>(m) * top_k + tok_cnt[m]++] = pos;
            }
        }

        const u32 act_blks = static_cast<u32>(act_blocks);
        const u32 b1_tasks = U_u32 * act_blks;
        const bool pf_outer = !is_moe_kernel_opt_disabled();
        const bool routed_v2_nta = is_routed_v2_c054_enabled();
        const int pf_v3 = routed_prefetch_v3_c058_mode();
        const bool dyn_sched = is_moe_dynamic_sched_c048_enabled();
        const bool swiglu_amax = is_swiglu_amax_c048_enabled();
        std::atomic<u32> b1_next{0u};

        // Barrier 1: Split Gate+Up+SwiGLU+Q8K into (expert, 256-row block) tasks
        const auto t_b1p0 = prof_moe_c069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        pool.parallel_for(0, num_threads, [&](u64 tid_u64) {
            const u32 tid = static_cast<u32>(tid_u64);
            f32* gate_buf = ws.tl_batch_gate[tid].data();
            f32* up_buf = ws.tl_batch_up[tid].data();
            for (u32 task = dyn_sched ? b1_next.fetch_add(1u, std::memory_order_relaxed) : tid;
                 task < b1_tasks;
                 task = dyn_sched ? b1_next.fetch_add(1u, std::memory_order_relaxed) : (task + num_threads)) {
                const u32 idx = task / act_blks;
                const u32 blk = task % act_blks;
                const auto& grp = ws.batch_unique_experts[idx];
                const u32 exp_id = grp.expert_idx;
                const u32 off = grp.offset;
                const u32 cnt = grp.count;
                const u64 r_beg = static_cast<u64>(blk) * cpu::kQK_K;
                const u64 r_end = r_beg + cpu::kQK_K;

                const u8* exp_gate_base = weights.gate_exps_data + static_cast<u64>(exp_id) * gate_stride;
                const u8* exp_up_base = weights.up_exps_data + static_cast<u64>(exp_id) * up_stride;

                if (cnt == 1u) {
                    if (ws.batch_assignments[off].weight == 0.0f) {
                        continue;
                    }
                    const u32 tok_m = ws.batch_assignments[off].token_idx;
                    const LocalBlockQ8K* q8_in = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                    for (u64 r = r_beg; r < r_end; r += 4u) {
                        const u64 lr = r - r_beg;
                        if (pf_v3 == 0 && r + 4u < r_end) {
                            const u8* ahead = exp_gate_base + (r + 4u) * gate_row_bytes;
                            if (routed_v2_nta) {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * gate_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * gate_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * gate_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * gate_row_bytes), _MM_HINT_NTA);
                            } else {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * gate_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * gate_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * gate_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * gate_row_bytes), _MM_HINT_T0);
                            }
                        } else if (pf_v3 == 2 && r + 4u < r_end) {
                            const u8* cur = exp_gate_base + r * gate_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 1u * gate_row_bytes + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 2u * gate_row_bytes + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 3u * gate_row_bytes + 256u), _MM_HINT_NTA);
                        }
                        const u8* g_base = exp_gate_base + r * gate_row_bytes;
                        f32 gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
                        dot_q4k_q8k_4rows_avx2(g_base, g_base + gate_row_bytes, g_base + 2u * gate_row_bytes, g_base + 3u * gate_row_bytes, q8_in, hidden, gv0, gv1, gv2, gv3);
                        gate_buf[lr + 0u] = gv0;
                        gate_buf[lr + 1u] = gv1;
                        gate_buf[lr + 2u] = gv2;
                        gate_buf[lr + 3u] = gv3;
                    }
                    for (u64 r = r_beg; r < r_end; r += 4u) {
                        const u64 lr = r - r_beg;
                        if (pf_v3 == 0 && r + 4u < r_end) {
                            const u8* ahead = exp_up_base + (r + 4u) * up_row_bytes;
                            if (routed_v2_nta) {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * up_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * up_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * up_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * up_row_bytes), _MM_HINT_NTA);
                            } else {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * up_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * up_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * up_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * up_row_bytes), _MM_HINT_T0);
                            }
                        } else if (pf_v3 == 2 && r + 4u < r_end) {
                            const u8* cur = exp_up_base + r * up_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 1u * up_row_bytes + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 2u * up_row_bytes + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 3u * up_row_bytes + 256u), _MM_HINT_NTA);
                        }
                        const u8* u_base = exp_up_base + r * up_row_bytes;
                        f32 uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
                        dot_q4k_q8k_4rows_avx2(u_base, u_base + up_row_bytes, u_base + 2u * up_row_bytes, u_base + 3u * up_row_bytes, q8_in, hidden, uv0, uv1, uv2, uv3);
                        up_buf[lr + 0u] = uv0;
                        up_buf[lr + 1u] = uv1;
                        up_buf[lr + 2u] = uv2;
                        up_buf[lr + 3u] = uv3;
                    }
                    if (swiglu_amax) {
                        const f32 amax = cpu::swiglu_amax_avx2(gate_buf, up_buf, gate_buf, cpu::kQK_K);
                        quantize_row_q8k_256_with_amax(gate_buf, ws.batch_q8k_acts[static_cast<u64>(off) * act_blocks + blk], amax);
                    } else {
                        cpu::swiglu_avx2(gate_buf, up_buf, gate_buf, cpu::kQK_K);
                        quantize_row_q8k(gate_buf, ws.batch_q8k_acts.data() + static_cast<u64>(off) * act_blocks + blk, cpu::kQK_K);
                    }
                } else {
                    const LocalBlockQ8K* y_ptrs[4]{};
                    for (u32 t = 0; t < cnt; ++t) {
                        const u32 tok_m = ws.batch_assignments[off + t].token_idx;
                        y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                    }
                    for (u64 r = r_beg; r < r_end; r += 2u) {
                        const u64 lr = r - r_beg;
                        if (pf_v3 == 0 && pf_outer && r + 2u < r_end) {
                            const u8* ahead = exp_gate_base + (r + 2u) * gate_row_bytes;
                            const int h = routed_v2_nta ? _MM_HINT_NTA : _MM_HINT_T0;
                            if (routed_v2_nta) {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + gate_row_bytes), _MM_HINT_NTA);
                            } else {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + gate_row_bytes), _MM_HINT_T0);
                            }
                            (void)h;
                        } else if (pf_v3 == 2 && r + 2u < r_end) {
                            const u8* cur = exp_gate_base + r * gate_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + gate_row_bytes + 256u), _MM_HINT_NTA);
                        }
                        const u8* gate_r0 = exp_gate_base + r * gate_row_bytes;
                        f32 gv0[4]{}, gv1[4]{};
                        dot_q4k_q8k_2rows_m_tokens_avx2(gate_r0, gate_r0 + gate_row_bytes, y_ptrs, cnt, hidden, gv0, gv1);
                        for (u32 t = 0; t < cnt; ++t) {
                            gate_buf[static_cast<u64>(t) * cpu::kQK_K + lr + 0u] = gv0[t];
                            gate_buf[static_cast<u64>(t) * cpu::kQK_K + lr + 1u] = gv1[t];
                        }
                    }
                    for (u64 r = r_beg; r < r_end; r += 2u) {
                        const u64 lr = r - r_beg;
                        if (pf_v3 == 0 && pf_outer && r + 2u < r_end) {
                            const u8* ahead = exp_up_base + (r + 2u) * up_row_bytes;
                            if (routed_v2_nta) {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + up_row_bytes), _MM_HINT_NTA);
                            } else {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + up_row_bytes), _MM_HINT_T0);
                            }
                        } else if (pf_v3 == 2 && r + 2u < r_end) {
                            const u8* cur = exp_up_base + r * up_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + up_row_bytes + 256u), _MM_HINT_NTA);
                        }
                        const u8* up_r0 = exp_up_base + r * up_row_bytes;
                        f32 uv0[4]{}, uv1[4]{};
                        dot_q4k_q8k_2rows_m_tokens_avx2(up_r0, up_r0 + up_row_bytes, y_ptrs, cnt, hidden, uv0, uv1);
                        for (u32 t = 0; t < cnt; ++t) {
                            up_buf[static_cast<u64>(t) * cpu::kQK_K + lr + 0u] = uv0[t];
                            up_buf[static_cast<u64>(t) * cpu::kQK_K + lr + 1u] = uv1[t];
                        }
                    }
                    if (swiglu_amax) {
                        for (u32 t = 0; t < cnt; ++t) {
                            const u64 t_off = static_cast<u64>(t) * cpu::kQK_K;
                            const f32 amax = cpu::swiglu_amax_avx2(gate_buf + t_off, up_buf + t_off, gate_buf + t_off, cpu::kQK_K);
                            quantize_row_q8k_256_with_amax(gate_buf + t_off, ws.batch_q8k_acts[static_cast<u64>(off + t) * act_blocks + blk], amax);
                        }
                    } else {
                        cpu::swiglu_avx2(gate_buf, up_buf, gate_buf, static_cast<u64>(cnt) * cpu::kQK_K);
                        for (u32 t = 0; t < cnt; ++t) {
                            quantize_row_q8k(
                                gate_buf + static_cast<u64>(t) * cpu::kQK_K,
                                ws.batch_q8k_acts.data() + static_cast<u64>(off + t) * act_blocks + blk,
                                cpu::kQK_K);
                        }
                    }
                }
            }
        });
        if (prof_moe_c069) {
            moe_prof_state().b1_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_b1p0).count();
        }
        barriers += 1u;

        // Barrier 2: Split Down into (expert, 4-tile) tasks overwriting ws.batch_assign_out
        const auto t_b2p0 = prof_moe_c069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        constexpr u32 kDownTiles = 2u;
        const u64 tile_rows = hidden / kDownTiles;
        const u32 b2_tasks = U_u32 * kDownTiles;
        std::atomic<u32> b2_next{0u};
        pool.parallel_for(0, num_threads, [&](u64 tid_u64) {
            const u32 tid = static_cast<u32>(tid_u64);
            for (u32 task = dyn_sched ? b2_next.fetch_add(1u, std::memory_order_relaxed) : tid;
                 task < b2_tasks;
                 task = dyn_sched ? b2_next.fetch_add(1u, std::memory_order_relaxed) : (task + num_threads)) {
                const u32 idx = task / kDownTiles;
                const u32 tile = task % kDownTiles;
                const auto& grp = ws.batch_unique_experts[idx];
                const u32 exp_id = grp.expert_idx;
                const u32 off = grp.offset;
                const u32 cnt = grp.count;
                const u64 r_beg = static_cast<u64>(tile) * tile_rows;
                const u64 r_end = r_beg + tile_rows;
                const u8* exp_down_base = weights.down_exps_data + static_cast<u64>(exp_id) * down_stride;

                if (cnt == 1u) {
                    const f32 w = ws.batch_assignments[off].weight;
                    const LocalBlockQ8K* act_ptr = ws.batch_q8k_acts.data() + static_cast<u64>(off) * act_blocks;
                    f32* dst = ws.batch_assign_out.data() + static_cast<u64>(off) * hidden;
                    if (w == 0.0f) {
                        std::memset(dst + r_beg, 0, static_cast<size_t>(tile_rows) * sizeof(f32));
                        continue;
                    }
                    for (u64 r = r_beg; r < r_end; r += 4u) {
                        if (pf_v3 == 0 && r + 4u < r_end) {
                            const u8* ahead = exp_down_base + (r + 4u) * down_row_bytes;
                            if (routed_v2_nta) {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * down_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * down_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * down_row_bytes), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * down_row_bytes), _MM_HINT_NTA);
                            } else {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * down_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * down_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * down_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * down_row_bytes), _MM_HINT_T0);
                            }
                        } else if (pf_v3 == 2 && r + 4u < r_end) {
                            const u8* cur = exp_down_base + r * down_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 1u * down_row_bytes + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 2u * down_row_bytes + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 3u * down_row_bytes + 256u), _MM_HINT_NTA);
                        }
                        const u8* d_base = exp_down_base + r * down_row_bytes;
                        f32 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        dot_q4k_q8k_4rows_avx2(d_base, d_base + down_row_bytes, d_base + 2u * down_row_bytes, d_base + 3u * down_row_bytes, act_ptr, moe_inter, d0, d1, d2, d3);
                        dst[r + 0u] = w * d0;
                        dst[r + 1u] = w * d1;
                        dst[r + 2u] = w * d2;
                        dst[r + 3u] = w * d3;
                    }
                } else {
                    const LocalBlockQ8K* act_ptrs[4]{};
                    f32 weights_tok[4]{};
                    f32* dsts[4]{};
                    for (u32 t = 0; t < cnt; ++t) {
                        act_ptrs[t] = ws.batch_q8k_acts.data() + static_cast<u64>(off + t) * act_blocks;
                        weights_tok[t] = ws.batch_assignments[off + t].weight;
                        dsts[t] = ws.batch_assign_out.data() + static_cast<u64>(off + t) * hidden;
                    }
                    for (u64 r = r_beg; r < r_end; r += 2u) {
                        if (pf_v3 == 0 && pf_outer && r + 2u < r_end) {
                            const u8* ahead = exp_down_base + (r + 2u) * down_row_bytes;
                            if (routed_v2_nta) {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_NTA);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + down_row_bytes), _MM_HINT_NTA);
                            } else {
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + down_row_bytes), _MM_HINT_T0);
                            }
                        } else if (pf_v3 == 2 && r + 2u < r_end) {
                            const u8* cur = exp_down_base + r * down_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(cur + 256u), _MM_HINT_NTA);
                            _mm_prefetch(reinterpret_cast<const char*>(cur + down_row_bytes + 256u), _MM_HINT_NTA);
                        }
                        const u8* down_r0 = exp_down_base + r * down_row_bytes;
                        f32 dv0[4]{}, dv1[4]{};
                        dot_q4k_q8k_2rows_m_tokens_avx2(down_r0, down_r0 + down_row_bytes, act_ptrs, cnt, moe_inter, dv0, dv1);
                        for (u32 t = 0; t < cnt; ++t) {
                            dsts[t][r + 0u] = weights_tok[t] * dv0[t];
                            dsts[t][r + 1u] = weights_tok[t] * dv1[t];
                        }
                    }
                }
            }
        });
        if (prof_moe_c069) {
            moe_prof_state().b2_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_b2p0).count();
        }
        barriers += 1u;
    } else if (use_single_barrier) {
        // Campaign 028: Skip LPT sort when every unique expert has count == 1 (uniform 1-token cost).
        bool has_multi = false;
        for (const auto& grp : ws.batch_unique_experts) {
            if (grp.count > 1u) {
                has_multi = true;
                break;
            }
        }
        if (has_multi) {
            // Longest-processing-time-first load balancing
            std::sort(
                ws.batch_unique_experts.begin(),
                ws.batch_unique_experts.end(),
                [](const MoeWorkspace::UniqueExpertGroup& a, const MoeWorkspace::UniqueExpertGroup& b) {
                    if (a.count != b.count) {
                        return a.count > b.count;
                    }
                    return a.expert_idx < b.expert_idx;
                });
        }

        // Campaign 033/040: Deterministic static snake LPT partitioning over sorted unique experts.
        // Preserves deterministic tl_batch_out[tid] accumulation order while alternating pass
        // direction and reversing any partial tail pass so extra (U % num_threads) experts go
        // to the lightest-loaded workers instead of piling onto tid=0 alongside idx=0.
        const u32 U_u32 = static_cast<u32>(U);
        const bool use_snake = is_snake_lpt_enabled();

        u32 gpu_start = 0u;
        static const bool gpu_offload_disabled = []() {
            const char* v = std::getenv("WININFER_DISABLE_MOE_GPU_OFFLOAD_C073");
            return v != nullptr && v[0] == '1';
        }();
        static const i32 gpu_offload_cap_env = []() {
            const char* v = std::getenv("WININFER_MOE_GPU_EXPERTS_C073");
            if (v == nullptr) return -1;
            return std::atoi(v);
        }();
        if (!gpu_offload_disabled && gpu_offload_cap_env != 0 &&
            shared_gpu_launched && ws.gpu_moe_offload != nullptr &&
            batch_m >= 32u && batch_m <= cuda::GpuMoeOffload::kMaxBatchM &&
            use_q4k_in && use_q4k_down &&
            (hidden % 256u == 0u) && (moe_inter % 256u == 0u)) {
            const u32 default_cap = (batch_m >= 128u) ? 28u : 16u;
            const u32 cap = (gpu_offload_cap_env > 0) ? static_cast<u32>(gpu_offload_cap_env) : default_cap;
            const u32 max_n = (std::min)(cap, U_u32 / 2u);
            u32 gpu_n = 0u;
            while (gpu_n < max_n && ws.batch_unique_experts[gpu_n].count >= 2u) {
                ++gpu_n;
            }
            if (gpu_n > 0u &&
                ws.gpu_moe_offload->ensure_init(
                    static_cast<u32>(hidden), static_cast<u32>(moe_inter),
                    gate_stride + up_stride + down_stride)) {
                const size_t out_floats = static_cast<size_t>(batch_m) * static_cast<size_t>(hidden);
                if (ws.moe_gpu_out.size() < out_floats) {
                    ws.moe_gpu_out.resize(out_floats);
                }
                ws.gpu_offload_jobs.resize(gpu_n);
                ws.gpu_offload_assigns.clear();
                u32 running_a = 0u;
                for (u32 g = 0u; g < gpu_n; ++g) {
                    const auto& grp = ws.batch_unique_experts[g];
                    ws.gpu_offload_jobs[g] = {grp.expert_idx, running_a, grp.count};
                    for (u32 t = 0u; t < grp.count; ++t) {
                        const auto& a = ws.batch_assignments[grp.offset + t];
                        ws.gpu_offload_assigns.push_back({a.token_idx, a.weight});
                    }
                    running_a += grp.count;
                }
                if (ws.gpu_moe_offload->launch_async(
                        weights.gate_exps_data, gate_stride,
                        weights.up_exps_data, up_stride,
                        weights.down_exps_data, down_stride,
                        reinterpret_cast<const cuda::MoeOffloadQ8K*>(ws.batch_q8k_inputs.data()),
                        ws.gpu_offload_jobs.data(), gpu_n,
                        ws.gpu_offload_assigns.data(), running_a,
                        batch_m, static_cast<u32>(hidden), static_cast<u32>(moe_inter),
                        ws.moe_gpu_out.data(),
                        shared_done_ev)) {
                    gpu_offload_launched = true;
                    gpu_start = gpu_n;
                }
            }
        }

        const u32 cpu_rem = U_u32 - gpu_start;
        pool.parallel_for(0, num_threads, [&](u64 tid_u64) {
            const u32 tid = static_cast<u32>(tid_u64);
            f32* tl_out = ws.tl_batch_out[tid].data();
            std::memset(tl_out, 0, static_cast<u64>(batch_m) * hidden * sizeof(f32));
            f32* gate_buf = ws.tl_batch_gate[tid].data();
            f32* up_buf = ws.tl_batch_up[tid].data();
            LocalBlockQ8K* act_q8k = ws.tl_batch_act_q8k[tid].data();

            for (u32 pass = 0u, base = 0u; base < cpu_rem; ++pass, base += num_threads) {
                const bool rev = use_snake && ((pass & 1u) != 0u || (base + num_threads > cpu_rem && base > 0u));
                const u32 slot = rev ? (num_threads - 1u - tid) : tid;
                const u32 idx = gpu_start + base + slot;
                if (idx >= U_u32) {
                    continue;
                }
                const auto& grp = ws.batch_unique_experts[idx];
                const u32 exp_id = grp.expert_idx;
                const u32 off = grp.offset;
                const u32 cnt = grp.count;

                const u8* exp_gate_base = weights.gate_exps_data + static_cast<u64>(exp_id) * gate_stride;
                const u8* exp_up_base = weights.up_exps_data + static_cast<u64>(exp_id) * up_stride;
                const u8* exp_down_base = weights.down_exps_data + static_cast<u64>(exp_id) * down_stride;

                // Gate + Up + SiLU
                if (cnt == 1u && use_q4k_in && (moe_inter % 4u == 0)) {
                    const u32 tok_m = ws.batch_assignments[off].token_idx;
                    const LocalBlockQ8K* q8_in = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;

                    for (u64 r = 0; r < moe_inter; r += 4u) {
                        if (r + 4u < moe_inter) {
                            const u8* ahead = exp_gate_base + (r + 4u) * gate_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * gate_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * gate_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * gate_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * gate_row_bytes), _MM_HINT_T0);
                        }
                        const u8* g_base = exp_gate_base + r * gate_row_bytes;
                        f32 gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f, gv3 = 0.0f;
                        dot_q4k_q8k_4rows_avx2(g_base, g_base + gate_row_bytes, g_base + 2u * gate_row_bytes, g_base + 3u * gate_row_bytes, q8_in, hidden, gv0, gv1, gv2, gv3);
                        gate_buf[r + 0u] = gv0;
                        gate_buf[r + 1u] = gv1;
                        gate_buf[r + 2u] = gv2;
                        gate_buf[r + 3u] = gv3;
                    }

                    for (u64 r = 0; r < moe_inter; r += 4u) {
                        if (r + 4u < moe_inter) {
                            const u8* ahead = exp_up_base + (r + 4u) * up_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * up_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * up_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * up_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * up_row_bytes), _MM_HINT_T0);
                        }
                        const u8* u_base = exp_up_base + r * up_row_bytes;
                        f32 uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
                        dot_q4k_q8k_4rows_avx2(u_base, u_base + up_row_bytes, u_base + 2u * up_row_bytes, u_base + 3u * up_row_bytes, q8_in, hidden, uv0, uv1, uv2, uv3);
                        up_buf[r + 0u] = uv0;
                        up_buf[r + 1u] = uv1;
                        up_buf[r + 2u] = uv2;
                        up_buf[r + 3u] = uv3;
                    }

                    cpu::swiglu_avx2(gate_buf, up_buf, gate_buf, moe_inter);
                } else {
                    if (use_q4k_in) {
                        // Campaign 033: Hoist y_ptrs[4] construction out of Gate/Up row loops
                        // when cnt <= 4 (always true for MTP K=2 where S=3).
                        if (cnt <= 4u) {
                            const LocalBlockQ8K* y_ptrs[4]{};
                            for (u32 t = 0; t < cnt; ++t) {
                                const u32 tok_m = ws.batch_assignments[off + t].token_idx;
                                y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                            }
                            const bool pf_outer = !is_moe_kernel_opt_disabled();
                            u64 r = 0;
                            for (; r + 1u < moe_inter; r += 2u) {
                                if (pf_outer && r + 2u < moe_inter) {
                                    const u8* ahead = exp_gate_base + (r + 2u) * gate_row_bytes;
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead + gate_row_bytes), _MM_HINT_T0);
                                }
                                const u8* gate_r0 = exp_gate_base + r * gate_row_bytes;
                                const u8* gate_r1 = gate_r0 + gate_row_bytes;
                                f32 gv0[4]{}, gv1[4]{};
                                dot_q4k_q8k_2rows_m_tokens_avx2(gate_r0, gate_r1, y_ptrs, cnt, hidden, gv0, gv1);
                                for (u32 t = 0; t < cnt; ++t) {
                                    gate_buf[static_cast<u64>(t) * moe_inter + r + 0u] = gv0[t];
                                    gate_buf[static_cast<u64>(t) * moe_inter + r + 1u] = gv1[t];
                                }
                            }
                            for (; r < moe_inter; ++r) {
                                const u8* gate_row = exp_gate_base + r * gate_row_bytes;
                                f32 gv[4]{};
                                dot_q4k_q8k_m_tokens_avx2(gate_row, y_ptrs, cnt, hidden, gv);
                                for (u32 t = 0; t < cnt; ++t) {
                                    gate_buf[static_cast<u64>(t) * moe_inter + r] = gv[t];
                                }
                            }
                            r = 0;
                            for (; r + 1u < moe_inter; r += 2u) {
                                if (pf_outer && r + 2u < moe_inter) {
                                    const u8* ahead = exp_up_base + (r + 2u) * up_row_bytes;
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead + up_row_bytes), _MM_HINT_T0);
                                }
                                const u8* up_r0 = exp_up_base + r * up_row_bytes;
                                const u8* up_r1 = up_r0 + up_row_bytes;
                                f32 uv0[4]{}, uv1[4]{};
                                dot_q4k_q8k_2rows_m_tokens_avx2(up_r0, up_r1, y_ptrs, cnt, hidden, uv0, uv1);
                                for (u32 t = 0; t < cnt; ++t) {
                                    up_buf[static_cast<u64>(t) * moe_inter + r + 0u] = uv0[t];
                                    up_buf[static_cast<u64>(t) * moe_inter + r + 1u] = uv1[t];
                                }
                            }
                            for (; r < moe_inter; ++r) {
                                const u8* up_row = exp_up_base + r * up_row_bytes;
                                f32 uv[4]{};
                                dot_q4k_q8k_m_tokens_avx2(up_row, y_ptrs, cnt, hidden, uv);
                                for (u32 t = 0; t < cnt; ++t) {
                                    up_buf[static_cast<u64>(t) * moe_inter + r] = uv[t];
                                }
                            }
                        } else if (cnt <= 8u && !is_moe_kernel_opt_disabled() && is_c039_opt_enabled()) {
                            const LocalBlockQ8K* y_ptrs[8]{};
                            for (u32 t = 0; t < cnt; ++t) {
                                const u32 tok_m = ws.batch_assignments[off + t].token_idx;
                                y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                            }
                            u64 r = 0;
                            for (; r + 1u < moe_inter; r += 2u) {
                                if (r + 2u < moe_inter) {
                                    const u8* ahead = exp_gate_base + (r + 2u) * gate_row_bytes;
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead + gate_row_bytes), _MM_HINT_T0);
                                }
                                const u8* gate_r0 = exp_gate_base + r * gate_row_bytes;
                                const u8* gate_r1 = gate_r0 + gate_row_bytes;
                                f32 gv0[8]{}, gv1[8]{};
                                dot_q4k_q8k_2rows_m8_onepass_avx2(gate_r0, gate_r1, y_ptrs, cnt, hidden, gv0, gv1);
                                for (u32 t = 0; t < cnt; ++t) {
                                    gate_buf[static_cast<u64>(t) * moe_inter + r + 0u] = gv0[t];
                                    gate_buf[static_cast<u64>(t) * moe_inter + r + 1u] = gv1[t];
                                }
                            }
                            for (; r < moe_inter; ++r) {
                                const u8* gate_row = exp_gate_base + r * gate_row_bytes;
                                for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                                    const u32 tc = (std::min)(4u, cnt - t0);
                                    f32 gv[4]{};
                                    dot_q4k_q8k_m_tokens_avx2(gate_row, y_ptrs + t0, tc, hidden, gv);
                                    for (u32 t = 0; t < tc; ++t) {
                                        gate_buf[static_cast<u64>(t0 + t) * moe_inter + r] = gv[t];
                                    }
                                }
                            }
                            r = 0;
                            for (; r + 1u < moe_inter; r += 2u) {
                                if (r + 2u < moe_inter) {
                                    const u8* ahead = exp_up_base + (r + 2u) * up_row_bytes;
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead + up_row_bytes), _MM_HINT_T0);
                                }
                                const u8* up_r0 = exp_up_base + r * up_row_bytes;
                                const u8* up_r1 = up_r0 + up_row_bytes;
                                f32 uv0[8]{}, uv1[8]{};
                                dot_q4k_q8k_2rows_m8_onepass_avx2(up_r0, up_r1, y_ptrs, cnt, hidden, uv0, uv1);
                                for (u32 t = 0; t < cnt; ++t) {
                                    up_buf[static_cast<u64>(t) * moe_inter + r + 0u] = uv0[t];
                                    up_buf[static_cast<u64>(t) * moe_inter + r + 1u] = uv1[t];
                                }
                            }
                            for (; r < moe_inter; ++r) {
                                const u8* up_row = exp_up_base + r * up_row_bytes;
                                for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                                    const u32 tc = (std::min)(4u, cnt - t0);
                                    f32 uv[4]{};
                                    dot_q4k_q8k_m_tokens_avx2(up_row, y_ptrs + t0, tc, hidden, uv);
                                    for (u32 t = 0; t < tc; ++t) {
                                        up_buf[static_cast<u64>(t0 + t) * moe_inter + r] = uv[t];
                                    }
                                }
                            }
                        } else {
                            const bool pf_outer = !is_moe_kernel_opt_disabled();
                            const bool use_m8 = pf_outer && is_c039_opt_enabled();
                            u64 r = 0;
                            for (; r + 1u < moe_inter; r += 2u) {
                                if (pf_outer && r + 2u < moe_inter) {
                                    const u8* ahead = exp_gate_base + (r + 2u) * gate_row_bytes;
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead + gate_row_bytes), _MM_HINT_T0);
                                }
                                const u8* gate_r0 = exp_gate_base + r * gate_row_bytes;
                                const u8* gate_r1 = gate_r0 + gate_row_bytes;
                                const u32 step = use_m8 ? 8u : 4u;
                                for (u32 t0 = 0; t0 < cnt; t0 += step) {
                                    const u32 tc = (std::min)(step, cnt - t0);
                                    const LocalBlockQ8K* y_ptrs[8]{};
                                    for (u32 t = 0; t < tc; ++t) {
                                        const u32 tok_m = ws.batch_assignments[off + t0 + t].token_idx;
                                        y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                                    }
                                    f32 gv0[8]{}, gv1[8]{};
                                    if (tc >= 5u) {
                                        dot_q4k_q8k_2rows_m8_onepass_avx2(gate_r0, gate_r1, y_ptrs, tc, hidden, gv0, gv1);
                                    } else {
                                        dot_q4k_q8k_2rows_m_tokens_avx2(gate_r0, gate_r1, y_ptrs, tc, hidden, gv0, gv1);
                                    }
                                    for (u32 t = 0; t < tc; ++t) {
                                        gate_buf[static_cast<u64>(t0 + t) * moe_inter + r + 0u] = gv0[t];
                                        gate_buf[static_cast<u64>(t0 + t) * moe_inter + r + 1u] = gv1[t];
                                    }
                                }
                            }
                            for (; r < moe_inter; ++r) {
                                const u8* gate_row = exp_gate_base + r * gate_row_bytes;
                                for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                                    const u32 tc = (std::min)(4u, cnt - t0);
                                    const LocalBlockQ8K* y_ptrs[4]{};
                                    for (u32 t = 0; t < tc; ++t) {
                                        const u32 tok_m = ws.batch_assignments[off + t0 + t].token_idx;
                                        y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                                    }
                                    f32 gv[4]{};
                                    dot_q4k_q8k_m_tokens_avx2(gate_row, y_ptrs, tc, hidden, gv);
                                    for (u32 t = 0; t < tc; ++t) {
                                        gate_buf[static_cast<u64>(t0 + t) * moe_inter + r] = gv[t];
                                    }
                                }
                            }
                            r = 0;
                            for (; r + 1u < moe_inter; r += 2u) {
                                if (pf_outer && r + 2u < moe_inter) {
                                    const u8* ahead = exp_up_base + (r + 2u) * up_row_bytes;
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                    _mm_prefetch(reinterpret_cast<const char*>(ahead + up_row_bytes), _MM_HINT_T0);
                                }
                                const u8* up_r0 = exp_up_base + r * up_row_bytes;
                                const u8* up_r1 = up_r0 + up_row_bytes;
                                const u32 step = use_m8 ? 8u : 4u;
                                for (u32 t0 = 0; t0 < cnt; t0 += step) {
                                    const u32 tc = (std::min)(step, cnt - t0);
                                    const LocalBlockQ8K* y_ptrs[8]{};
                                    for (u32 t = 0; t < tc; ++t) {
                                        const u32 tok_m = ws.batch_assignments[off + t0 + t].token_idx;
                                        y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                                    }
                                    f32 uv0[8]{}, uv1[8]{};
                                    if (tc >= 5u) {
                                        dot_q4k_q8k_2rows_m8_onepass_avx2(up_r0, up_r1, y_ptrs, tc, hidden, uv0, uv1);
                                    } else {
                                        dot_q4k_q8k_2rows_m_tokens_avx2(up_r0, up_r1, y_ptrs, tc, hidden, uv0, uv1);
                                    }
                                    for (u32 t = 0; t < tc; ++t) {
                                        up_buf[static_cast<u64>(t0 + t) * moe_inter + r + 0u] = uv0[t];
                                        up_buf[static_cast<u64>(t0 + t) * moe_inter + r + 1u] = uv1[t];
                                    }
                                }
                            }
                            for (; r < moe_inter; ++r) {
                                const u8* up_row = exp_up_base + r * up_row_bytes;
                                for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                                    const u32 tc = (std::min)(4u, cnt - t0);
                                    const LocalBlockQ8K* y_ptrs[4]{};
                                    for (u32 t = 0; t < tc; ++t) {
                                        const u32 tok_m = ws.batch_assignments[off + t0 + t].token_idx;
                                        y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                                    }
                                    f32 uv[4]{};
                                    dot_q4k_q8k_m_tokens_avx2(up_row, y_ptrs, tc, hidden, uv);
                                    for (u32 t = 0; t < tc; ++t) {
                                        up_buf[static_cast<u64>(t0 + t) * moe_inter + r] = uv[t];
                                    }
                                }
                            }
                        }
                    } else {
                        for (u64 r = 0; r < moe_inter; ++r) {
                            const u8* gate_row = exp_gate_base + r * gate_row_bytes;
                            const u8* up_row = exp_up_base + r * up_row_bytes;
                            for (u32 t = 0; t < cnt; ++t) {
                                const u32 tok_m = ws.batch_assignments[off + t].token_idx;
                                const f32* xm = input_batch + static_cast<u64>(tok_m) * hidden;
                                gate_buf[static_cast<u64>(t) * moe_inter + r] = dot_quant_row_avx2(weights.gate_exps_type, gate_row, xm, hidden);
                                up_buf[static_cast<u64>(t) * moe_inter + r] = dot_quant_row_avx2(weights.up_exps_type, up_row, xm, hidden);
                            }
                        }
                    }

                    const u64 act_elems = static_cast<u64>(cnt) * moe_inter;
                    cpu::swiglu_avx2(gate_buf, up_buf, gate_buf, act_elems);
                }

                // Q8_K Activation Quantization inside worker
                if (use_q4k_down) {
                    for (u32 t = 0; t < cnt; ++t) {
                        quantize_row_q8k(
                            gate_buf + static_cast<u64>(t) * moe_inter,
                            act_q8k + static_cast<u64>(t) * act_blocks,
                            moe_inter);
                    }
                }

                // Down Projection + Thread-Local Accumulate
                if (cnt == 1u && use_q4k_down && (hidden % 4u == 0)) {
                    const auto& asg = ws.batch_assignments[off];
                    const f32 w = asg.weight;
                    f32* out_row = tl_out + static_cast<u64>(asg.token_idx) * hidden;
                    for (u64 r = 0; r < hidden; r += 4u) {
                        if (r + 4u < hidden) {
                            const u8* ahead = exp_down_base + (r + 4u) * down_row_bytes;
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 0u * down_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 1u * down_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 2u * down_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(ahead + 3u * down_row_bytes), _MM_HINT_T0);
                        }
                        const u8* d_base = exp_down_base + r * down_row_bytes;
                        f32 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        dot_q4k_q8k_4rows_avx2(d_base, d_base + down_row_bytes, d_base + 2u * down_row_bytes, d_base + 3u * down_row_bytes, act_q8k, moe_inter, d0, d1, d2, d3);
                        out_row[r + 0u] += w * d0;
                        out_row[r + 1u] += w * d1;
                        out_row[r + 2u] += w * d2;
                        out_row[r + 3u] += w * d3;
                    }
                } else if (use_q4k_down) {
                    if (cnt <= 4u) {
                        const LocalBlockQ8K* y_ptrs[4]{};
                        f32* out_rows[4]{};
                        f32 weights_tok[4]{};
                        for (u32 t = 0; t < cnt; ++t) {
                            y_ptrs[t] = act_q8k + static_cast<u64>(t) * act_blocks;
                            const auto& asg = ws.batch_assignments[off + t];
                            out_rows[t] = tl_out + static_cast<u64>(asg.token_idx) * hidden;
                            weights_tok[t] = asg.weight;
                        }
                        const bool pf_outer = !is_moe_kernel_opt_disabled();
                        u64 r = 0;
                        for (; r + 1u < hidden; r += 2u) {
                            if (pf_outer && r + 2u < hidden) {
                                const u8* ahead = exp_down_base + (r + 2u) * down_row_bytes;
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + down_row_bytes), _MM_HINT_T0);
                            }
                            const u8* down_r0 = exp_down_base + r * down_row_bytes;
                            const u8* down_r1 = down_r0 + down_row_bytes;
                            f32 dv0[4]{}, dv1[4]{};
                            dot_q4k_q8k_2rows_m_tokens_avx2(down_r0, down_r1, y_ptrs, cnt, moe_inter, dv0, dv1);
                            for (u32 t = 0; t < cnt; ++t) {
                                out_rows[t][r + 0u] += weights_tok[t] * dv0[t];
                                out_rows[t][r + 1u] += weights_tok[t] * dv1[t];
                            }
                        }
                        for (; r < hidden; ++r) {
                            const u8* down_row = exp_down_base + r * down_row_bytes;
                            f32 dv[4]{};
                            dot_q4k_q8k_m_tokens_avx2(down_row, y_ptrs, cnt, moe_inter, dv);
                            for (u32 t = 0; t < cnt; ++t) {
                                out_rows[t][r] += weights_tok[t] * dv[t];
                            }
                        }
                    } else if (cnt <= 8u && !is_moe_kernel_opt_disabled() && is_c039_opt_enabled()) {
                        const LocalBlockQ8K* y_ptrs[8]{};
                        f32* out_rows[8]{};
                        f32 weights_tok[8]{};
                        for (u32 t = 0; t < cnt; ++t) {
                            y_ptrs[t] = act_q8k + static_cast<u64>(t) * act_blocks;
                            const auto& asg = ws.batch_assignments[off + t];
                            out_rows[t] = tl_out + static_cast<u64>(asg.token_idx) * hidden;
                            weights_tok[t] = asg.weight;
                        }
                        u64 r = 0;
                        for (; r + 1u < hidden; r += 2u) {
                            if (r + 2u < hidden) {
                                const u8* ahead = exp_down_base + (r + 2u) * down_row_bytes;
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + down_row_bytes), _MM_HINT_T0);
                            }
                            const u8* down_r0 = exp_down_base + r * down_row_bytes;
                            const u8* down_r1 = down_r0 + down_row_bytes;
                            f32 dv0[8]{}, dv1[8]{};
                            dot_q4k_q8k_2rows_m8_onepass_avx2(down_r0, down_r1, y_ptrs, cnt, moe_inter, dv0, dv1);
                            for (u32 t = 0; t < cnt; ++t) {
                                out_rows[t][r + 0u] += weights_tok[t] * dv0[t];
                                out_rows[t][r + 1u] += weights_tok[t] * dv1[t];
                            }
                        }
                        for (; r < hidden; ++r) {
                            const u8* down_row = exp_down_base + r * down_row_bytes;
                            for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                                const u32 tc = (std::min)(4u, cnt - t0);
                                f32 dv[4]{};
                                dot_q4k_q8k_m_tokens_avx2(down_row, y_ptrs + t0, tc, moe_inter, dv);
                                for (u32 t = 0; t < tc; ++t) {
                                    out_rows[t0 + t][r] += weights_tok[t0 + t] * dv[t];
                                }
                            }
                        }
                    } else {
                        const bool pf_outer = !is_moe_kernel_opt_disabled();
                        const bool use_m8 = pf_outer && is_c039_opt_enabled();
                        u64 r = 0;
                        for (; r + 1u < hidden; r += 2u) {
                            if (pf_outer && r + 2u < hidden) {
                                const u8* ahead = exp_down_base + (r + 2u) * down_row_bytes;
                                _mm_prefetch(reinterpret_cast<const char*>(ahead), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(ahead + down_row_bytes), _MM_HINT_T0);
                            }
                            const u8* down_r0 = exp_down_base + r * down_row_bytes;
                            const u8* down_r1 = down_r0 + down_row_bytes;
                            const u32 step = use_m8 ? 8u : 4u;
                            for (u32 t0 = 0; t0 < cnt; t0 += step) {
                                const u32 tc = (std::min)(step, cnt - t0);
                                const LocalBlockQ8K* y_ptrs[8]{};
                                for (u32 t = 0; t < tc; ++t) {
                                    y_ptrs[t] = act_q8k + static_cast<u64>(t0 + t) * act_blocks;
                                }
                                f32 dv0[8]{}, dv1[8]{};
                                if (tc >= 5u) {
                                    dot_q4k_q8k_2rows_m8_onepass_avx2(down_r0, down_r1, y_ptrs, tc, moe_inter, dv0, dv1);
                                } else {
                                    dot_q4k_q8k_2rows_m_tokens_avx2(down_r0, down_r1, y_ptrs, tc, moe_inter, dv0, dv1);
                                }
                                for (u32 t = 0; t < tc; ++t) {
                                    const auto& asg = ws.batch_assignments[off + t0 + t];
                                    f32* out_ptr = tl_out + static_cast<u64>(asg.token_idx) * hidden + r;
                                    out_ptr[0] += asg.weight * dv0[t];
                                    out_ptr[1] += asg.weight * dv1[t];
                                }
                            }
                        }
                        for (; r < hidden; ++r) {
                            const u8* down_row = exp_down_base + r * down_row_bytes;
                            for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                                const u32 tc = (std::min)(4u, cnt - t0);
                                const LocalBlockQ8K* y_ptrs[4]{};
                                for (u32 t = 0; t < tc; ++t) {
                                    y_ptrs[t] = act_q8k + static_cast<u64>(t0 + t) * act_blocks;
                                }
                                f32 dv[4]{};
                                dot_q4k_q8k_m_tokens_avx2(down_row, y_ptrs, tc, moe_inter, dv);
                                for (u32 t = 0; t < tc; ++t) {
                                    const auto& asg = ws.batch_assignments[off + t0 + t];
                                    tl_out[static_cast<u64>(asg.token_idx) * hidden + r] += asg.weight * dv[t];
                                }
                            }
                        }
                    }
                } else {
                    for (u64 r = 0; r < hidden; ++r) {
                        const u8* down_row = exp_down_base + r * down_row_bytes;
                        for (u32 t = 0; t < cnt; ++t) {
                            const auto& asg = ws.batch_assignments[off + t];
                            const f32* act_ptr = gate_buf + static_cast<u64>(t) * moe_inter;
                            const f32 d_val = dot_quant_row_avx2(weights.down_exps_type, down_row, act_ptr, moe_inter);
                            tl_out[static_cast<u64>(asg.token_idx) * hidden + r] += asg.weight * d_val;
                        }
                    }
                }
            }
        });
        barriers += 1u;
    } else {
        // Small U (< 12) or single-threaded: row-parallel loop
        std::memset(output_batch, 0, static_cast<u64>(batch_m) * hidden * sizeof(f32));
        for (const auto& grp : ws.batch_unique_experts) {
            const u32 exp_id = grp.expert_idx;
            const u32 off = grp.offset;
            const u32 cnt = grp.count;

            const u8* exp_gate_base = weights.gate_exps_data + static_cast<u64>(exp_id) * gate_stride;
            const u8* exp_up_base = weights.up_exps_data + static_cast<u64>(exp_id) * up_stride;
            const u8* exp_down_base = weights.down_exps_data + static_cast<u64>(exp_id) * down_stride;

            pool.parallel_for(0, moe_inter, [&](u64 r) {
                const u8* gate_row = exp_gate_base + r * gate_row_bytes;
                const u8* up_row = exp_up_base + r * up_row_bytes;

                for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                    const u32 tc = (std::min)(4u, cnt - t0);
                    if (use_q4k_in) {
                        const LocalBlockQ8K* y_ptrs[4]{};
                        for (u32 t = 0; t < tc; ++t) {
                            const u32 tok_m = ws.batch_assignments[off + t0 + t].token_idx;
                            y_ptrs[t] = ws.batch_q8k_inputs.data() + static_cast<u64>(tok_m) * in_blocks;
                        }
                        f32 gv[4]{}, uv[4]{};
                        dot_q4k_q8k_m_tokens_avx2(gate_row, y_ptrs, tc, hidden, gv);
                        dot_q4k_q8k_m_tokens_avx2(up_row, y_ptrs, tc, hidden, uv);
                        for (u32 t = 0; t < tc; ++t) {
                            ws.batch_routed_act[static_cast<u64>(off + t0 + t) * moe_inter + r] = silu_scalar(gv[t]) * uv[t];
                        }
                    } else {
                        for (u32 t = 0; t < tc; ++t) {
                            const u32 tok_m = ws.batch_assignments[off + t0 + t].token_idx;
                            const f32* xm = input_batch + static_cast<u64>(tok_m) * hidden;
                            const f32 g = dot_quant_row_avx2(weights.gate_exps_type, gate_row, xm, hidden);
                            const f32 u = dot_quant_row_avx2(weights.up_exps_type, up_row, xm, hidden);
                            ws.batch_routed_act[static_cast<u64>(off + t0 + t) * moe_inter + r] = silu_scalar(g) * u;
                        }
                    }
                }
            });

            if (use_q4k_down) {
                for (u32 t = 0; t < cnt; ++t) {
                    quantize_row_q8k(
                        ws.batch_routed_act.data() + static_cast<u64>(off + t) * moe_inter,
                        ws.batch_q8k_acts.data() + static_cast<u64>(off + t) * act_blocks,
                        moe_inter);
                }
            }

            pool.parallel_for(0, hidden, [&](u64 r) {
                const u8* down_row = exp_down_base + r * down_row_bytes;
                for (u32 t0 = 0; t0 < cnt; t0 += 4u) {
                    const u32 tc = (std::min)(4u, cnt - t0);
                    if (use_q4k_down) {
                        const LocalBlockQ8K* y_ptrs[4]{};
                        for (u32 t = 0; t < tc; ++t) {
                            y_ptrs[t] = ws.batch_q8k_acts.data() + static_cast<u64>(off + t0 + t) * act_blocks;
                        }
                        f32 dv[4]{};
                        dot_q4k_q8k_m_tokens_avx2(down_row, y_ptrs, tc, moe_inter, dv);
                        for (u32 t = 0; t < tc; ++t) {
                            const auto& asg = ws.batch_assignments[off + t0 + t];
                            output_batch[static_cast<u64>(asg.token_idx) * hidden + r] += asg.weight * dv[t];
                        }
                    } else {
                        for (u32 t = 0; t < tc; ++t) {
                            const auto& asg = ws.batch_assignments[off + t0 + t];
                            const f32* act_ptr = ws.batch_routed_act.data() + static_cast<u64>(off + t0 + t) * moe_inter;
                            const f32 d_val = dot_quant_row_avx2(weights.down_exps_type, down_row, act_ptr, moe_inter);
                            output_batch[static_cast<u64>(asg.token_idx) * hidden + r] += asg.weight * d_val;
                        }
                    }
                }
            });
            barriers += 2u;
        }
    }

    const f64 routed_gemm_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_routed0).count();
    if (ws.profile_timing) {
        ws.routed_b1_ms += routed_gemm_ms;
    }

    // 3. Shared Expert + Final Reduction Barrier
    const auto t_sh0 = std::chrono::steady_clock::now();
    const bool has_shared =
        (weights.shared_gate_data != nullptr &&
         weights.shared_up_data != nullptr &&
         weights.shared_down_data != nullptr &&
         sh_inter > 0);

    // Campaign 034: Fused single-pass Q8_0 shared-expert path for batch_m in [1, 4].
    // Reduces real dispatch_parallel barriers from 4/layer -> 2/layer (saves 80 real
    // barriers per 40-layer verify step) and cuts Q8_0 weight traffic in half at S=3
    // (eliminating the 2x weight read in vec_dot_q8_0_4rows_m_tokens_avx2).
    const bool can_use_fused_shared =
        has_shared &&
        !shared_gpu_launched &&
        !is_fused_shared_disabled() &&
        batch_m >= 1u && batch_m <= 4u &&
        weights.shared_gate_type == cpu::kGGMLTypeQ8_0 &&
        weights.shared_up_type == cpu::kGGMLTypeQ8_0 &&
        weights.shared_down_type == cpu::kGGMLTypeQ8_0 &&
        (hidden % 32u == 0u) && (hidden % 2u == 0u) &&
        (sh_inter % 32u == 0u) && (sh_inter % 2u == 0u) &&
        (weights.shared_out_gate_data == nullptr || weights.shared_out_gate_type == cpu::kGGMLTypeF32);

    if (shared_gpu_launched) {
        const auto t_fin0 = prof_moe_c069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        Status fst = ws.cuda_backend->shared_expert_batch_finish(ws.shared_gpu_out.data(), batch_m, static_cast<u32>(hidden));
        if (!fst.is_ok()) {
            if (gpu_offload_launched) (void)ws.gpu_moe_offload->finish();
            return fst;
        }
        if (gpu_offload_launched && !ws.gpu_moe_offload->finish()) {
            return Status::error(StatusCode::InternalError, "GpuMoeOffload finish failed");
        }
        const auto t_og0 = prof_moe_c069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof_moe_c069) {
            moe_prof_state().finish_ms += std::chrono::duration<f64, std::milli>(t_og0 - t_fin0).count();
        }
        // 0-barrier single-row F32 shared_out_gate + sigmoid
        if (weights.shared_out_gate_data != nullptr && weights.shared_out_gate_type == cpu::kGGMLTypeF32) {
            const f32* og = reinterpret_cast<const f32*>(weights.shared_out_gate_data);
            for (u32 m = 0; m < batch_m; ++m) {
                const f32 s = dot_f32_avx2_local(og, input_batch + static_cast<u64>(m) * hidden, hidden);
                ws.batch_shared_scale[m] = 1.0f / (1.0f + std::exp(-s));
            }
        } else {
            for (u32 m = 0; m < batch_m; ++m) {
                ws.batch_shared_scale[m] = 1.0f;
            }
        }
        const auto t_red0 = prof_moe_c069 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof_moe_c069) {
            moe_prof_state().outgate_ms += std::chrono::duration<f64, std::milli>(t_red0 - t_og0).count();
        }
        // Final reduction combining GPU shared output + routed outputs
        const u64 total_out = static_cast<u64>(batch_m) * hidden;
        if (use_moe_split) {
            const u64 hidden_v8 = hidden & ~u64{7};
            const f32* gpu_out = ws.shared_gpu_out.data();
            const f32* sc_ptr = ws.batch_shared_scale.data();
            auto reduce_tok = [&](u32 m) {
                const u64 row_off = static_cast<u64>(m) * hidden;
                const __m256 v_sc = _mm256_set1_ps(sc_ptr[m]);
                const f32* src_g = gpu_out + row_off;
                f32* dst = output_batch + row_off;
                const u32* pos_ptr = ws.batch_token_assign_pos.data() + static_cast<u64>(m) * top_k;
                u64 r = 0;
                for (; r < hidden_v8; r += 8u) {
                    __m256 acc = _mm256_mul_ps(v_sc, _mm256_loadu_ps(src_g + r));
                    for (u32 i = 0; i < top_k; ++i) {
                        acc = _mm256_add_ps(acc, _mm256_loadu_ps(ws.batch_assign_out.data() + static_cast<u64>(pos_ptr[i]) * hidden + r));
                    }
                    _mm256_storeu_ps(dst + r, acc);
                }
                for (; r < hidden; ++r) {
                    f32 ts = sc_ptr[m] * src_g[r];
                    for (u32 i = 0; i < top_k; ++i) {
                        ts += ws.batch_assign_out[static_cast<u64>(pos_ptr[i]) * hidden + r];
                    }
                    dst[r] = ts;
                }
            };
            for (u32 m = 0; m < batch_m; ++m) {
                reduce_tok(m);
            }
        } else if (use_single_barrier) {
            const u32 red_threads = (std::min)(6u, num_threads);
            const f32* tl_ptrs[cpu::ThreadPool::kMaxThreads]{};
            for (u32 t = 0; t < num_threads; ++t) {
                tl_ptrs[t] = ws.tl_batch_out[t].data();
            }
            const f32* gpu_out = ws.shared_gpu_out.data();
            const f32* moe_gpu = gpu_offload_launched ? ws.moe_gpu_out.data() : nullptr;
            const f32* sc_ptr = ws.batch_shared_scale.data();
            const u64 hidden_v8 = hidden & ~u64{7};
            auto reduce_rows = [&](u32 m_beg, u32 m_end) {
                for (u32 m = m_beg; m < m_end; ++m) {
                    const u64 row_off = static_cast<u64>(m) * hidden;
                    const f32 sc_m = sc_ptr[m];
                    const __m256 v_sc = _mm256_set1_ps(sc_m);
                    const f32* src_g = gpu_out + row_off;
                    const f32* src_mg = moe_gpu ? (moe_gpu + row_off) : nullptr;
                    f32* dst = output_batch + row_off;
                    u64 r = 0;
                    for (; r < hidden_v8; r += 8u) {
                        __m256 v0 = _mm256_mul_ps(v_sc, _mm256_loadu_ps(src_g + r));
                        __m256 v1 = src_mg ? _mm256_loadu_ps(src_mg + r) : _mm256_setzero_ps();
                        u32 t = 0;
                        for (; t + 1u < num_threads; t += 2u) {
                            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(tl_ptrs[t] + row_off + r));
                            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(tl_ptrs[t + 1u] + row_off + r));
                        }
                        if (t < num_threads) {
                            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(tl_ptrs[t] + row_off + r));
                        }
                        _mm256_storeu_ps(dst + r, _mm256_add_ps(v0, v1));
                    }
                    for (; r < hidden; ++r) {
                        f32 ts = sc_m * src_g[r] + (src_mg ? src_mg[r] : 0.0f);
                        for (u32 t = 0; t < num_threads; ++t) {
                            ts += tl_ptrs[t][row_off + r];
                        }
                        dst[r] = ts;
                    }
                }
            };
            if (batch_m >= 8u && red_threads > 1u) {
                pool.parallel_for(0, red_threads, [&](u64 tid_u64) {
                    const u32 tid = static_cast<u32>(tid_u64);
                    const u32 m_beg = (batch_m * tid) / red_threads;
                    const u32 m_end = (batch_m * (tid + 1u)) / red_threads;
                    reduce_rows(m_beg, m_end);
                });
            } else {
                reduce_rows(0u, batch_m);
            }
        } else {
            pool.parallel_for_range(0, total_out, [&](u64 beg, u64 end) {
                for (u64 idx = beg; idx < end; ++idx) {
                    const u32 m = static_cast<u32>(idx / hidden);
                    output_batch[idx] += ws.batch_shared_scale[m] * ws.shared_gpu_out[idx];
                }
            });
        }
        if (prof_moe_c069) {
            auto& mp = moe_prof_state();
            mp.reduce_ms += std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_red0).count();
            ++mp.layers;
            if (mp.layers % 680u == 0u) {
                std::fprintf(stderr,
                    "[MOEPROF] layers=%llu avg_ms/layer: launch=%.3f finish=%.3f outgate=%.3f reduce=%.3f | b1=%.3f b2=%.3f | sum=%.3f\n",
                    (unsigned long long)mp.layers,
                    mp.launch_ms / 680.0, mp.finish_ms / 680.0, mp.outgate_ms / 680.0, mp.reduce_ms / 680.0,
                    mp.b1_ms / 680.0, mp.b2_ms / 680.0,
                    (mp.launch_ms + mp.finish_ms + mp.outgate_ms + mp.reduce_ms + mp.b1_ms + mp.b2_ms) / 680.0);
                mp = MoeProfC069{mp.layers};
            }
        }
    } else if (can_use_fused_shared) {
        const u64 sh_row_bytes = (hidden / 32u) * sizeof(cpu::BlockQ8_0);
        const u64 dn_row_bytes = (sh_inter / 32u) * sizeof(cpu::BlockQ8_0);
        const bool use_c046_shared = !is_shared_c046_opt_disabled();

        // Barrier 1: Fused shared Gate + Up + SiLU -> ws.batch_shared_act
        if (use_c046_shared) {
            pool.parallel_for_range(0, sh_inter / 2u, [&](u64 g_beg, u64 g_end) {
                for (u64 g = g_beg; g < g_end; ++g) {
                    const u64 r = g * 2u;
                    const u8* g0 = weights.shared_gate_data + (r + 0u) * sh_row_bytes;
                    const u8* g1 = g0 + sh_row_bytes;
                    const u8* u0 = weights.shared_up_data + (r + 0u) * sh_row_bytes;
                    const u8* u1 = u0 + sh_row_bytes;
                    if (g + 1u < g_end) {
                        _mm_prefetch(reinterpret_cast<const char*>(g0 + 2u * sh_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(g1 + 2u * sh_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(u0 + 2u * sh_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(u1 + 2u * sh_row_bytes), _MM_HINT_T0);
                    }
                    f32 gv0[4]{}, gv1[4]{};
                    f32 uv0[4]{}, uv1[4]{};
                    dispatch_q8_0_2rows_mt_avx2(g0, g1, input_batch, hidden, batch_m, gv0, gv1);
                    dispatch_q8_0_2rows_mt_avx2(u0, u1, input_batch, hidden, batch_m, uv0, uv1);
                    for (u32 m = 0; m < batch_m; ++m) {
                        f32* dst = ws.batch_shared_act.data() + static_cast<u64>(m) * sh_inter + r;
                        dst[0] = silu_scalar(gv0[m]) * uv0[m];
                        dst[1] = silu_scalar(gv1[m]) * uv1[m];
                    }
                }
            });
        } else {
            pool.parallel_for(0, sh_inter / 2u, [&](u64 g) {
                const u64 r = g * 2u;
                const u8* g0 = weights.shared_gate_data + (r + 0u) * sh_row_bytes;
                const u8* g1 = g0 + sh_row_bytes;
                const u8* u0 = weights.shared_up_data + (r + 0u) * sh_row_bytes;
                const u8* u1 = u0 + sh_row_bytes;
                f32 gv0[4]{}, gv1[4]{};
                f32 uv0[4]{}, uv1[4]{};
                dispatch_q8_0_2rows_mt_avx2(g0, g1, input_batch, hidden, batch_m, gv0, gv1);
                dispatch_q8_0_2rows_mt_avx2(u0, u1, input_batch, hidden, batch_m, uv0, uv1);
                for (u32 m = 0; m < batch_m; ++m) {
                    f32* dst = ws.batch_shared_act.data() + static_cast<u64>(m) * sh_inter + r;
                    dst[0] = silu_scalar(gv0[m]) * uv0[m];
                    dst[1] = silu_scalar(gv1[m]) * uv1[m];
                }
            });
        }
        barriers += 1u;

        // 0-barrier single-row F32 shared_out_gate + sigmoid
        if (weights.shared_out_gate_data != nullptr) {
            const f32* og = reinterpret_cast<const f32*>(weights.shared_out_gate_data);
            for (u32 m = 0; m < batch_m; ++m) {
                const f32 s = dot_f32_avx2_local(og, input_batch + static_cast<u64>(m) * hidden, hidden);
                ws.batch_shared_scale[m] = 1.0f / (1.0f + std::exp(-s));
            }
        } else {
            for (u32 m = 0; m < batch_m; ++m) {
                ws.batch_shared_scale[m] = 1.0f;
            }
        }

        // Barrier 2: Fused shared Down + final tl_batch_out reduction -> output_batch
        if (!is_moe_c043_simd_disabled() && (hidden % 8u == 0u)) {
            if (use_c046_shared) {
                pool.parallel_for_range(0, hidden / 8u, [&](u64 g8_beg, u64 g8_end) {
                    const f32* assign_ptrs[32]{};
                    u32 b_beg[48]{};
                    u32 b_end[48]{};
                    if (use_moe_split) {
                        const f32* base_out = ws.batch_assign_out.data();
                        if (use_moe_split_exact) {
                            const u32 nb = batch_m * num_threads;
                            for (u32 b = 0; b < nb; ++b) {
                                b_beg[b] = ws.batch_tid_offsets[b];
                                b_end[b] = ws.batch_tid_offsets[b + 1u];
                            }
                            for (u32 i = 0; i < static_cast<u32>(total_assign); ++i) {
                                assign_ptrs[i] = base_out + static_cast<u64>(ws.batch_token_assign_pos[i]) * hidden;
                            }
                        } else {
                            for (u32 i = 0; i < static_cast<u32>(total_assign); ++i) {
                                assign_ptrs[i] = base_out + static_cast<u64>(ws.batch_token_assign_pos[i]) * hidden;
                            }
                        }
                    }

                    for (u64 g8 = g8_beg; g8 < g8_end; ++g8) {
                        const u64 r = g8 * 8u;
                        alignas(32) f32 dv[4][8]{};
                        for (u64 sub = 0; sub < 4u; ++sub) {
                            const u64 sr = r + sub * 2u;
                            const u8* d0 = weights.shared_down_data + (sr + 0u) * dn_row_bytes;
                            const u8* d1 = d0 + dn_row_bytes;
                            if (sub + 1u < 4u) {
                                _mm_prefetch(reinterpret_cast<const char*>(d0 + 2u * dn_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(d1 + 2u * dn_row_bytes), _MM_HINT_T0);
                            }
                            f32 dv0[4]{}, dv1[4]{};
                            dispatch_q8_0_2rows_mt_avx2(d0, d1, ws.batch_shared_act.data(), sh_inter, batch_m, dv0, dv1);
                            for (u32 m = 0; m < batch_m; ++m) {
                                dv[m][sub * 2u + 0u] = dv0[m];
                                dv[m][sub * 2u + 1u] = dv1[m];
                            }
                        }
                        if (use_moe_split) {
                            if (use_moe_split_exact) {
                                for (u32 m = 0; m < batch_m; ++m) {
                                    const u64 base = static_cast<u64>(m) * hidden + r;
                                    __m256 v_sum = _mm256_setzero_ps();
                                    const u32 m_off = m * num_threads;
                                    for (u32 t = 0; t < num_threads; ++t) {
                                        const u32 beg = b_beg[m_off + t];
                                        const u32 end = b_end[m_off + t];
                                        __m256 v_t = _mm256_setzero_ps();
                                        for (u32 i = beg; i < end; ++i) {
                                            v_t = _mm256_add_ps(v_t, _mm256_loadu_ps(assign_ptrs[i] + r));
                                        }
                                        v_sum = _mm256_add_ps(v_sum, v_t);
                                    }
                                    const __m256 v_dv = _mm256_load_ps(dv[m]);
                                    const __m256 v_sc = _mm256_set1_ps(ws.batch_shared_scale[m]);
                                    _mm256_storeu_ps(output_batch + base, _mm256_add_ps(v_sum, _mm256_mul_ps(v_sc, v_dv)));
                                }
                            } else {
                                for (u32 m = 0; m < batch_m; ++m) {
                                    const u64 base = static_cast<u64>(m) * hidden + r;
                                    __m256 v_sum = _mm256_setzero_ps();
                                    const u32 m_off = m * top_k;
                                    for (u32 k = 0; k < top_k; ++k) {
                                        v_sum = _mm256_add_ps(v_sum, _mm256_loadu_ps(assign_ptrs[m_off + k] + r));
                                    }
                                    const __m256 v_dv = _mm256_load_ps(dv[m]);
                                    const __m256 v_sc = _mm256_set1_ps(ws.batch_shared_scale[m]);
                                    _mm256_storeu_ps(output_batch + base, _mm256_add_ps(v_sum, _mm256_mul_ps(v_sc, v_dv)));
                                }
                            }
                        } else if (use_single_barrier) {
                            for (u32 m = 0; m < batch_m; ++m) {
                                const u64 base = static_cast<u64>(m) * hidden + r;
                                __m256 v_sum = _mm256_setzero_ps();
                                for (u32 t = 0; t < num_threads; ++t) {
                                    v_sum = _mm256_add_ps(v_sum, _mm256_loadu_ps(ws.tl_batch_out[t].data() + base));
                                }
                                const __m256 v_dv = _mm256_load_ps(dv[m]);
                                const __m256 v_sc = _mm256_set1_ps(ws.batch_shared_scale[m]);
                                _mm256_storeu_ps(output_batch + base, _mm256_add_ps(v_sum, _mm256_mul_ps(v_sc, v_dv)));
                            }
                        } else {
                            for (u32 m = 0; m < batch_m; ++m) {
                                const u64 base = static_cast<u64>(m) * hidden + r;
                                const __m256 v_cur = _mm256_loadu_ps(output_batch + base);
                                const __m256 v_dv = _mm256_load_ps(dv[m]);
                                const __m256 v_sc = _mm256_set1_ps(ws.batch_shared_scale[m]);
                                _mm256_storeu_ps(output_batch + base, _mm256_add_ps(v_cur, _mm256_mul_ps(v_sc, v_dv)));
                            }
                        }
                    }
                });
            } else {
            pool.parallel_for(0, hidden / 8u, [&](u64 g8) {
                const u64 r = g8 * 8u;
                alignas(32) f32 dv[8][4]{};
                for (u64 sub = 0; sub < 4u; ++sub) {
                    const u64 sr = r + sub * 2u;
                    const u8* d0 = weights.shared_down_data + (sr + 0u) * dn_row_bytes;
                    const u8* d1 = d0 + dn_row_bytes;
                    f32 dv0[4]{}, dv1[4]{};
                    dispatch_q8_0_2rows_mt_avx2(d0, d1, ws.batch_shared_act.data(), sh_inter, batch_m, dv0, dv1);
                    for (u32 m = 0; m < batch_m; ++m) {
                        dv[sub * 2u + 0u][m] = dv0[m];
                        dv[sub * 2u + 1u][m] = dv1[m];
                    }
                }
                if (use_moe_split) {
                    for (u32 m = 0; m < batch_m; ++m) {
                        const u64 base = static_cast<u64>(m) * hidden + r;
                        __m256 v_sum = _mm256_setzero_ps();
                        if (use_moe_split_exact) {
                            for (u32 t = 0; t < num_threads; ++t) {
                                const u32 beg = ws.batch_tid_offsets[m * num_threads + t];
                                const u32 end = ws.batch_tid_offsets[m * num_threads + t + 1u];
                                __m256 v_t = _mm256_setzero_ps();
                                for (u32 i = beg; i < end; ++i) {
                                    const u64 p = ws.batch_token_assign_pos[i];
                                    v_t = _mm256_add_ps(v_t, _mm256_loadu_ps(ws.batch_assign_out.data() + p * hidden + r));
                                }
                                v_sum = _mm256_add_ps(v_sum, v_t);
                            }
                        } else {
                            const u32* pos_ptr = ws.batch_token_assign_pos.data() + static_cast<u64>(m) * top_k;
                            for (u32 k = 0; k < top_k; ++k) {
                                const u64 p = pos_ptr[k];
                                v_sum = _mm256_add_ps(v_sum, _mm256_loadu_ps(ws.batch_assign_out.data() + p * hidden + r));
                            }
                        }
                        const __m256 v_dv = _mm256_setr_ps(
                            dv[0][m], dv[1][m], dv[2][m], dv[3][m],
                            dv[4][m], dv[5][m], dv[6][m], dv[7][m]);
                        const __m256 v_sc = _mm256_set1_ps(ws.batch_shared_scale[m]);
                        _mm256_storeu_ps(output_batch + base, _mm256_add_ps(v_sum, _mm256_mul_ps(v_sc, v_dv)));
                    }
                } else if (use_single_barrier) {
                    for (u32 m = 0; m < batch_m; ++m) {
                        const u64 base = static_cast<u64>(m) * hidden + r;
                        __m256 v_sum = _mm256_setzero_ps();
                        for (u32 t = 0; t < num_threads; ++t) {
                            v_sum = _mm256_add_ps(v_sum, _mm256_loadu_ps(ws.tl_batch_out[t].data() + base));
                        }
                        const __m256 v_dv = _mm256_setr_ps(
                            dv[0][m], dv[1][m], dv[2][m], dv[3][m],
                            dv[4][m], dv[5][m], dv[6][m], dv[7][m]);
                        const __m256 v_sc = _mm256_set1_ps(ws.batch_shared_scale[m]);
                        _mm256_storeu_ps(output_batch + base, _mm256_add_ps(v_sum, _mm256_mul_ps(v_sc, v_dv)));
                    }
                } else {
                    for (u32 m = 0; m < batch_m; ++m) {
                        const u64 base = static_cast<u64>(m) * hidden + r;
                        const __m256 v_cur = _mm256_loadu_ps(output_batch + base);
                        const __m256 v_dv = _mm256_setr_ps(
                            dv[0][m], dv[1][m], dv[2][m], dv[3][m],
                            dv[4][m], dv[5][m], dv[6][m], dv[7][m]);
                        const __m256 v_sc = _mm256_set1_ps(ws.batch_shared_scale[m]);
                        _mm256_storeu_ps(output_batch + base, _mm256_add_ps(v_cur, _mm256_mul_ps(v_sc, v_dv)));
                    }
                }
            });
            }
        } else {
            pool.parallel_for(0, hidden / 2u, [&](u64 g) {
                const u64 r = g * 2u;
                const u8* d0 = weights.shared_down_data + (r + 0u) * dn_row_bytes;
                const u8* d1 = d0 + dn_row_bytes;
                f32 dv0[4]{}, dv1[4]{};
                dispatch_q8_0_2rows_mt_avx2(d0, d1, ws.batch_shared_act.data(), sh_inter, batch_m, dv0, dv1);
                if (use_moe_split) {
                    for (u32 m = 0; m < batch_m; ++m) {
                        const u64 base = static_cast<u64>(m) * hidden + r;
                        f32 s0 = 0.0f;
                        f32 s1 = 0.0f;
                        if (use_moe_split_exact) {
                            for (u32 t = 0; t < num_threads; ++t) {
                                const u32 beg = ws.batch_tid_offsets[m * num_threads + t];
                                const u32 end = ws.batch_tid_offsets[m * num_threads + t + 1u];
                                f32 t0 = 0.0f;
                                f32 t1 = 0.0f;
                                for (u32 i = beg; i < end; ++i) {
                                    const u64 p = ws.batch_token_assign_pos[i];
                                    t0 += ws.batch_assign_out[p * hidden + r + 0u];
                                    t1 += ws.batch_assign_out[p * hidden + r + 1u];
                                }
                                s0 += t0;
                                s1 += t1;
                            }
                        } else {
                            const u32* pos_ptr = ws.batch_token_assign_pos.data() + static_cast<u64>(m) * top_k;
                            for (u32 k = 0; k < top_k; ++k) {
                                const u64 p = pos_ptr[k];
                                s0 += ws.batch_assign_out[p * hidden + r + 0u];
                                s1 += ws.batch_assign_out[p * hidden + r + 1u];
                            }
                        }
                        const f32 sc = ws.batch_shared_scale[m];
                        output_batch[base + 0u] = s0 + sc * dv0[m];
                        output_batch[base + 1u] = s1 + sc * dv1[m];
                    }
                } else if (use_single_barrier) {
                    for (u32 m = 0; m < batch_m; ++m) {
                        const u64 base = static_cast<u64>(m) * hidden + r;
                        f32 s0 = 0.0f;
                        f32 s1 = 0.0f;
                        for (u32 t = 0; t < num_threads; ++t) {
                            s0 += ws.tl_batch_out[t][base + 0u];
                            s1 += ws.tl_batch_out[t][base + 1u];
                        }
                        const f32 sc = ws.batch_shared_scale[m];
                        output_batch[base + 0u] = s0 + sc * dv0[m];
                        output_batch[base + 1u] = s1 + sc * dv1[m];
                    }
                } else {
                    for (u32 m = 0; m < batch_m; ++m) {
                        const u64 base = static_cast<u64>(m) * hidden + r;
                        const f32 sc = ws.batch_shared_scale[m];
                        output_batch[base + 0u] += sc * dv0[m];
                        output_batch[base + 1u] += sc * dv1[m];
                    }
                }
            });
        }
        barriers += 1u;
    } else {
        if (has_shared) {
            if (!is_supported_moe_type(weights.shared_gate_type) ||
                !is_supported_moe_type(weights.shared_up_type) ||
                !is_supported_moe_type(weights.shared_down_type)) {
                return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer_batch: unsupported shared expert tensor type");
            }

            st = cpu::gemm_quant_avx2(pool, weights.shared_gate_type, weights.shared_gate_data, input_batch, ws.batch_shared_gate.data(), batch_m, sh_inter, hidden);
            if (!st.is_ok()) return st;
            st = cpu::gemm_quant_avx2(pool, weights.shared_up_type, weights.shared_up_data, input_batch, ws.batch_shared_up.data(), batch_m, sh_inter, hidden);
            if (!st.is_ok()) return st;

            const u64 sh_total = static_cast<u64>(batch_m) * sh_inter;
            // Campaign 032: Replace 6-thread parallel scalar SiLU wake-up (~1536 elems for MTP K=2)
            // with single-thread vectorized AVX2 SwiGLU (eliminates 1 barrier per MoE layer).
            cpu::swiglu_avx2(
                ws.batch_shared_gate.data(),
                ws.batch_shared_up.data(),
                ws.batch_shared_act.data(),
                sh_total);

            st = cpu::gemm_quant_avx2(pool, weights.shared_down_type, weights.shared_down_data, ws.batch_shared_act.data(), ws.batch_shared_out.data(), batch_m, hidden, sh_inter);
            if (!st.is_ok()) return st;

            if (weights.shared_out_gate_data != nullptr) {
                if (!is_supported_moe_type(weights.shared_out_gate_type)) {
                    return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer_batch: unsupported shared gate type");
                }
                st = cpu::gemm_quant_avx2(pool, weights.shared_out_gate_type, weights.shared_out_gate_data, input_batch, ws.batch_shared_scale.data(), batch_m, 1, hidden);
                if (!st.is_ok()) return st;
                for (u32 m = 0; m < batch_m; ++m) {
                    ws.batch_shared_scale[m] = 1.0f / (1.0f + std::exp(-ws.batch_shared_scale[m]));
                }
            } else {
                std::fill(ws.batch_shared_scale.begin(), ws.batch_shared_scale.begin() + batch_m, 1.0f);
            }
        }

        const u64 total_out = static_cast<u64>(batch_m) * hidden;
        if (use_moe_split) {
            pool.parallel_for_range(0, total_out, [&](u64 r_begin, u64 r_end) {
                for (u64 idx = r_begin; idx < r_end; ++idx) {
                    const u64 tok_m = idx / hidden;
                    const u64 r = idx % hidden;
                    f32 sum = 0.0f;
                    if (use_moe_split_exact) {
                        for (u32 t = 0; t < num_threads; ++t) {
                            const u32 beg = ws.batch_tid_offsets[tok_m * num_threads + t];
                            const u32 end = ws.batch_tid_offsets[tok_m * num_threads + t + 1u];
                            f32 ts = 0.0f;
                            for (u32 i = beg; i < end; ++i) {
                                ts += ws.batch_assign_out[static_cast<u64>(ws.batch_token_assign_pos[i]) * hidden + r];
                            }
                            sum += ts;
                        }
                    } else {
                        const u32* pos_ptr = ws.batch_token_assign_pos.data() + tok_m * top_k;
                        for (u32 k = 0; k < top_k; ++k) {
                            sum += ws.batch_assign_out[static_cast<u64>(pos_ptr[k]) * hidden + r];
                        }
                    }
                    if (has_shared) {
                        sum += ws.batch_shared_scale[tok_m] * ws.batch_shared_out[idx];
                    }
                    output_batch[idx] = sum;
                }
            });
            barriers += 1u;
        } else if (use_single_barrier) {
            pool.parallel_for_range(0, total_out, [&](u64 r_begin, u64 r_end) {
                for (u64 idx = r_begin; idx < r_end; ++idx) {
                    f32 sum = 0.0f;
                    for (u32 t = 0; t < num_threads; ++t) {
                        sum += ws.tl_batch_out[t][idx];
                    }
                    if (has_shared) {
                        const u64 tok_m = idx / hidden;
                        sum += ws.batch_shared_scale[tok_m] * ws.batch_shared_out[idx];
                    }
                    output_batch[idx] = sum;
                }
            });
            barriers += 1u;
        } else if (has_shared) {
            pool.parallel_for_range(0, total_out, [&](u64 r_begin, u64 r_end) {
                for (u64 idx = r_begin; idx < r_end; ++idx) {
                    const u64 tok_m = idx / hidden;
                    output_batch[idx] += ws.batch_shared_scale[tok_m] * ws.batch_shared_out[idx];
                }
            });
            barriers += 1u;
        }
    }

    const f64 shared_ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t_sh0).count();
    if (ws.profile_timing) {
        ws.shared_ms += shared_ms;
    }

    ws.batch_stats.grouping_ms = grouping_ms;
    ws.batch_stats.routed_gemm_ms = routed_gemm_ms;
    ws.batch_stats.shared_ms = shared_ms;
    ws.batch_stats.unique_experts = U;
    ws.batch_stats.total_assignments = total_assign;
    ws.batch_stats.barriers = barriers;

    return Status::ok();
}

}  // namespace wininfer::moe
