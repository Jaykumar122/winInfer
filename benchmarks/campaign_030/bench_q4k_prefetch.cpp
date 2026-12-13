// WinInfer Campaign 030: Randomized Zen 2 Q4_K x Q8_K Prefetch Distance Microbenchmark
// Tests b+0 (HW only), b+1 (144B), b+2 (288B, C029), b+3 (432B), b+4 (576B), and b+2_T1
// over a DRAM-cold (~64 MB) pool of real Qwen4 expert shapes: Gate/Up [2048->512] & Down [512->2048].

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using f32 = float;
using f64 = double;

struct BlockQ4_K {
    u16 d;
    u16 dmin;
    u8 scales[12];
    u8 qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct LocalBlockQ8K {
    f32 d;
    std::array<i8, 256> qs;
    std::array<i16, 16> bsums;
};

static inline f32 fp16_to_fp32(u16 h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<i32>(h))));
}

static inline i32 hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static inline void unpack_q4k_scales(const u8* scales, u32& sc0, u32& sc1, u32& m0, u32& m1, u32 pair_idx) noexcept {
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

template <int kAhead, int kHint>
static void dot_q4k_q8k_4rows(
    const BlockQ4_K* x0,
    const BlockQ4_K* x1,
    const BlockQ4_K* x2,
    const BlockQ4_K* x3,
    const LocalBlockQ8K* y,
    u64 nb,
    f32& out0,
    f32& out1,
    f32& out2,
    f32& out3) noexcept {
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    f32 sf0 = 0.0f, sf1 = 0.0f, sf2 = 0.0f, sf3 = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        if constexpr (kAhead > 0) {
            if (b + static_cast<u64>(kAhead) < nb) {
                const char* p0 = reinterpret_cast<const char*>(&x0[b + kAhead]);
                const char* p1 = reinterpret_cast<const char*>(&x1[b + kAhead]);
                const char* p2 = reinterpret_cast<const char*>(&x2[b + kAhead]);
                const char* p3 = reinterpret_cast<const char*>(&x3[b + kAhead]);
                _mm_prefetch(p0, kHint);
                _mm_prefetch(p0 + 64, kHint);
                _mm_prefetch(p0 + 128, kHint);
                _mm_prefetch(p1, kHint);
                _mm_prefetch(p1 + 64, kHint);
                _mm_prefetch(p1 + 128, kHint);
                _mm_prefetch(p2, kHint);
                _mm_prefetch(p2 + 64, kHint);
                _mm_prefetch(p2 + 128, kHint);
                _mm_prefetch(p3, kHint);
                _mm_prefetch(p3 + 64, kHint);
                _mm_prefetch(p3 + 128, kHint);
            }
        }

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

            auto step_row = [&](const BlockQ4_K& blk, __m256i& acc, i32& sm) {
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

        sf0 += (fp16_to_fp32(x0[b].d) * yd) * static_cast<f32>(hsum_epi32(acc0)) - (fp16_to_fp32(x0[b].dmin) * yd) * static_cast<f32>(sm0);
        sf1 += (fp16_to_fp32(x1[b].d) * yd) * static_cast<f32>(hsum_epi32(acc1)) - (fp16_to_fp32(x1[b].dmin) * yd) * static_cast<f32>(sm1);
        sf2 += (fp16_to_fp32(x2[b].d) * yd) * static_cast<f32>(hsum_epi32(acc2)) - (fp16_to_fp32(x2[b].dmin) * yd) * static_cast<f32>(sm2);
        sf3 += (fp16_to_fp32(x3[b].d) * yd) * static_cast<f32>(hsum_epi32(acc3)) - (fp16_to_fp32(x3[b].dmin) * yd) * static_cast<f32>(sm3);
    }
    out0 = sf0; out1 = sf1; out2 = sf2; out3 = sf3;
}

struct Variant {
    const char* name;
    void (*fn)(const BlockQ4_K*, const BlockQ4_K*, const BlockQ4_K*, const BlockQ4_K*, const LocalBlockQ8K*, u64, f32&, f32&, f32&, f32&) noexcept;
};

static void run_shape(const char* label, u64 rows, u64 nb, u64 n_mats, int trials) {
    const u64 mat_blocks = rows * nb;
    const u64 total_blocks = n_mats * mat_blocks;
    const f64 bytes_per_pass = static_cast<f64>(total_blocks) * static_cast<f64>(sizeof(BlockQ4_K));

    std::mt19937 rng(42);
    std::vector<BlockQ4_K> W(total_blocks);
    for (u64 i = 0; i < total_blocks; ++i) {
        W[i].d = 0x3C00;     // 1.0 in fp16
        W[i].dmin = 0x3800;  // 0.5 in fp16
        for (int s = 0; s < 12; ++s) W[i].scales[s] = static_cast<u8>((i + s * 7) & 0x3F);
        for (int q = 0; q < 128; ++q) W[i].qs[q] = static_cast<u8>((i * 13 + q * 3) & 0xFF);
    }
    std::vector<LocalBlockQ8K> y(nb);
    for (u64 b = 0; b < nb; ++b) {
        y[b].d = 0.01f;
        for (int q = 0; q < 256; ++q) y[b].qs[q] = static_cast<i8>((q % 31) - 15);
        for (int s = 0; s < 16; ++s) y[b].bsums[s] = static_cast<i16>(s - 7);
    }

    const std::vector<Variant> variants = {
        {"b+0_HW",   &dot_q4k_q8k_4rows<0, _MM_HINT_T0>},
        {"b+1_T0",   &dot_q4k_q8k_4rows<1, _MM_HINT_T0>},
        {"b+2_T0",   &dot_q4k_q8k_4rows<2, _MM_HINT_T0>},
        {"b+3_T0",   &dot_q4k_q8k_4rows<3, _MM_HINT_T0>},
        {"b+4_T0",   &dot_q4k_q8k_4rows<4, _MM_HINT_T0>},
        {"b+2_T1",   &dot_q4k_q8k_4rows<2, _MM_HINT_T1>},
        {"b+2_NTA",  &dot_q4k_q8k_4rows<2, _MM_HINT_NTA>},
    };
    const size_t nv = variants.size();
    std::vector<std::vector<f64>> times_ms(nv);
    std::vector<f64> ref_sums(nv, 0.0);

    // Warm-up pass
    for (size_t v = 0; v < nv; ++v) {
        f32 o0, o1, o2, o3;
        variants[v].fn(&W[0], &W[nb], &W[2 * nb], &W[3 * nb], y.data(), nb, o0, o1, o2, o3);
        ref_sums[v] = static_cast<f64>(o0 + o1 + o2 + o3);
    }
    for (size_t v = 1; v < nv; ++v) {
        if (ref_sums[v] != ref_sums[0]) {
            std::fprintf(stderr, "[FAIL] Bit-exact mismatch on %s\n", variants[v].name);
            std::exit(1);
        }
    }

    // Randomized A/B order across all trials
    std::vector<size_t> order;
    for (int t = 0; t < trials; ++t) {
        std::vector<size_t> perm(nv);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (size_t v : perm) order.push_back(v);
    }

    volatile f64 sink = 0.0;
    for (size_t v : order) {
        const auto t0 = std::chrono::steady_clock::now();
        f64 acc = 0.0;
        for (u64 m = 0; m < n_mats; ++m) {
            const BlockQ4_K* wm = W.data() + m * mat_blocks;
            for (u64 r = 0; r < rows; r += 4u) {
                f32 o0, o1, o2, o3;
                variants[v].fn(
                    wm + (r + 0u) * nb, wm + (r + 1u) * nb,
                    wm + (r + 2u) * nb, wm + (r + 3u) * nb,
                    y.data(), nb, o0, o1, o2, o3);
                acc += o0 + o1 + o2 + o3;
            }
        }
        const f64 ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t0).count();
        sink = acc;
        times_ms[v].push_back(ms);
    }
    (void)sink;

    std::printf("\n=== Shape: %s (rows=%llu, nb=%llu, pool=%.1f MB, %d randomized trials) ===\n",
                label, static_cast<unsigned long long>(rows), static_cast<unsigned long long>(nb),
                bytes_per_pass / (1024.0 * 1024.0), trials);
    std::printf("  %-10s  median_ms   min_ms   max_ms   std_ms   eff_GB/s\n", "Variant");
    for (size_t v = 0; v < nv; ++v) {
        auto tv = times_ms[v];
        std::sort(tv.begin(), tv.end());
        const f64 med = tv[tv.size() / 2];
        const f64 mn = tv.front();
        const f64 mx = tv.back();
        f64 mean = 0.0;
        for (f64 x : tv) mean += x;
        mean /= static_cast<f64>(tv.size());
        f64 var = 0.0;
        for (f64 x : tv) var += (x - mean) * (x - mean);
        const f64 sd = std::sqrt(var / static_cast<f64>(tv.size()));
        const f64 gbs = (bytes_per_pass / (1024.0 * 1024.0 * 1024.0)) / (med / 1000.0);
        std::printf("  %-10s  %9.3f  %7.3f  %7.3f  %7.3f  %9.2f\n", variants[v].name, med, mn, mx, sd, gbs);
    }
}

int main() {
    run_shape("GateUp_2048x512", 512, 8, 128, 20);   // 128 experts * 589,824 B = 72.0 MB
    run_shape("Down_512x2048",   2048, 2, 128, 20);  // 128 experts * 589,824 B = 72.0 MB
    return 0;
}
