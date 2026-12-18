#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using f32 = float;
using f64 = double;

namespace {

inline constexpr u64 kQK_K = 256;
inline constexpr u64 kQ4K_BlockBytes = 144;
inline constexpr u64 kHidden = 2048;
inline constexpr u64 kInter = 512;
inline constexpr u64 kNumExperts = 256;
inline constexpr u64 kRowBytes = (kHidden / kQK_K) * kQ4K_BlockBytes; // 1152 B
inline constexpr u64 kMatBytes = kInter * kRowBytes;                  // 589,824 B (576 KiB)
inline constexpr u64 kExpertBytes = 3ULL * kMatBytes;                 // 1,769,472 B (1.6875 MiB)
inline constexpr u64 kLayerBytes = kNumExperts * kExpertBytes;        // 452,984,832 B (~432 MiB)

struct LocalBlockQ8K {
    f32 d = 0.0f;
    std::array<i8, kQK_K> qs{};
    std::array<i16, kQK_K / 16> bsums{};
};

f64 now_s() {
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER c{};
    QueryPerformanceCounter(&c);
    return static_cast<f64>(c.QuadPart) / static_cast<f64>(freq.QuadPart);
}

bool try_enable_large_pages() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) return false;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    if (!LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &tp.Privileges[0].Luid)) {
        CloseHandle(token);
        return false;
    }
    BOOL ok = AdjustTokenPrivileges(token, FALSE, &tp, 0, nullptr, nullptr);
    DWORD err = GetLastError();
    CloseHandle(token);
    return ok && (err == ERROR_SUCCESS);
}

inline f32 hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i s0 = _mm_add_epi32(lo, hi);
    const __m128i s1 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<f32>(_mm_cvtsi128_si32(s2));
}

inline void decode_scales(const u8* sc, u8* s, u8* m) noexcept {
    for (int j = 0; j < 4; ++j) {
        s[j] = sc[j] & 63u;
        m[j] = sc[j + 4] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        s[j] = static_cast<u8>((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        m[j] = static_cast<u8>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

// Production-faithful 4-row AVX2 Q4_K x Q8_K kernel with configurable prefetch distance & hint
template <int PF_DIST, int PF_HINT>
f32 run_mat_4rows(const u8* mat, const LocalBlockQ8K* y) noexcept {
    const u64 nb = kHidden / kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    f32 acc_tot = 0.0f;
    for (u64 r = 0; r < kInter; r += 4) {
        const u8* rows[4] = {
            mat + (r + 0) * kRowBytes,
            mat + (r + 1) * kRowBytes,
            mat + (r + 2) * kRowBytes,
            mat + (r + 3) * kRowBytes
        };
        if constexpr (PF_DIST > 0) {
            if (r + 4 < kInter) {
                const u8* ahead = mat + (r + 4) * kRowBytes;
                for (int pr = 0; pr < 4; ++pr) {
                    const char* p = reinterpret_cast<const char*>(ahead + pr * kRowBytes);
                    if constexpr (PF_HINT == 0) _mm_prefetch(p, _MM_HINT_T0);
                    else _mm_prefetch(p, _MM_HINT_NTA);
                }
            }
        }
        f32 sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (u64 b = 0; b < nb; ++b) {
            const f32 dy = y[b].d;
            for (int rr = 0; rr < 4; ++rr) {
                const u8* blk = rows[rr] + b * kQ4K_BlockBytes;
                if constexpr (PF_DIST >= 256) {
                    const char* p = reinterpret_cast<const char*>(blk + PF_DIST);
                    if constexpr (PF_HINT == 0) _mm_prefetch(p, _MM_HINT_T0);
                    else _mm_prefetch(p, _MM_HINT_NTA);
                }
                u16 dh_u = 0, dm_u = 0;
                std::memcpy(&dh_u, blk, 2);
                std::memcpy(&dm_u, blk + 2, 2);
                const f32 d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dh_u)));
                const f32 dmin = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dm_u)));
                u8 sc[8]{}, mn[8]{};
                decode_scales(blk + 4, sc, mn);
                i32 sum_min = 0;
                __m256i acc = _mm256_setzero_si256();
                const u8* qs = blk + 16;
                for (int g = 0; g < 4; ++g) {
                    const __m256i q4_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
                    const __m256i q4_lo = _mm256_and_si256(q4_raw, low_mask);
                    const __m256i q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_raw, 4), low_mask);
                    const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + g * 64));
                    const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + g * 64 + 32));
                    const __m256i p0 = _mm256_maddubs_epi16(q4_lo, q8_lo);
                    const __m256i p1 = _mm256_maddubs_epi16(q4_hi, q8_hi);
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p0, _mm256_set1_epi16(static_cast<i16>(sc[g * 2]))));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p1, _mm256_set1_epi16(static_cast<i16>(sc[g * 2 + 1]))));
                    const i32 b0 = y[b].bsums[g * 4] + y[b].bsums[g * 4 + 1];
                    const i32 b1 = y[b].bsums[g * 4 + 2] + y[b].bsums[g * 4 + 3];
                    sum_min += static_cast<i32>(mn[g * 2]) * b0 + static_cast<i32>(mn[g * 2 + 1]) * b1;
                }
                sums[rr] += d * dy * hsum_epi32(acc) - dmin * dy * static_cast<f32>(sum_min);
            }
        }
        acc_tot += sums[0] + sums[1] + sums[2] + sums[3];
    }
    return acc_tot;
}

template <int PF_DIST, int PF_HINT>
f64 bench_replay(const char* label, const u8* buf, const std::vector<u32>& order, const LocalBlockQ8K* q8, u32 num_rounds) {
    const u32 T = 6;
    const u32 E = static_cast<u32>(order.size()); // 24 unique experts/round (M=3 verify)
    std::atomic<u64> sink{0};
    const f64 t0 = now_s();
    std::vector<std::thread> threads;
    for (u32 t = 0; t < T; ++t) {
        threads.emplace_back([&, t]() {
            SetThreadAffinityMask(GetCurrentThread(), 1ULL << ((t * 2u) % 12u)); // 6 physical cores 0,2,4,6,8,10
            f32 acc = 0.0f;
            for (u32 rnd = 0; rnd < num_rounds; ++rnd) {
                // 3 matrices (gate, up, down) per expert
                for (u32 i = t; i < E * 3; i += T) {
                    const u32 exp_slot = i / 3;
                    const u32 mat_idx = i % 3;
                    const u32 exp_id = order[(rnd * E + exp_slot) % E];
                    const u8* mat = buf + static_cast<u64>(exp_id) * kExpertBytes + static_cast<u64>(mat_idx) * kMatBytes;
                    acc += run_mat_4rows<PF_DIST, PF_HINT>(mat, q8);
                }
            }
            u32 bits = 0;
            std::memcpy(&bits, &acc, 4);
            sink.fetch_add(bits, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();
    const f64 elapsed = now_s() - t0;
    const f64 total_gb = (static_cast<f64>(num_rounds) * E * kExpertBytes) / 1e9;
    const f64 gbs = total_gb / elapsed;
    const f64 ms_per_round = (elapsed * 1000.0) / num_rounds;
    if (sink.load() == 0xFFFFFFFFFFFFFFFFULL) std::printf("sink\n");
    std::printf("%-30s | %6.2f GB/s | %5.2f%% of 41.3 roof | %.2f ms/layer-round\n",
                label, gbs, (gbs / 41.34) * 100.0, ms_per_round);
    return gbs;
}

}  // namespace

int main() {
    std::printf("=== Campaign 054 Routed-Expert Replay (432 MiB Layer, 6T Phys 0,2,4,6,8,10) ===\n");
    std::vector<LocalBlockQ8K> q8(kHidden / kQK_K);
    for (auto& b : q8) { b.d = 0.01f; b.qs.fill(3); b.bsums.fill(48); }

    // 24 unique experts per M=3 verify round across 256 experts (random scattered vs contiguous 0..23)
    std::vector<u32> scattered(256), contiguous(256);
    std::mt19937 rng(54054);
    for (u32 i = 0; i < 256; ++i) { scattered[i] = i; contiguous[i] = i; }
    std::shuffle(scattered.begin(), scattered.end(), rng);
    scattered.resize(240);  // 10 rounds x 24 experts = 425 MiB (defeats 8 MiB L3!)
    contiguous.resize(240);

    // 1. Default 4 KiB pages
    const u64 alloc_sz = kLayerBytes;
    u8* buf_4k = static_cast<u8*>(VirtualAlloc(nullptr, alloc_sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    std::memset(buf_4k, 0x3A, alloc_sz);

    // 2. Large 2 MiB pages
    const bool lp = try_enable_large_pages();
    const u64 lp_min = lp ? GetLargePageMinimum() : 0;
    const u64 lp_sz = lp_min ? ((alloc_sz + lp_min - 1) / lp_min) * lp_min : 0;
    u8* buf_lp = lp_sz ? static_cast<u8*>(VirtualAlloc(nullptr, lp_sz, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE)) : nullptr;
    if (buf_lp) std::memset(buf_lp, 0x3A, alloc_sz);
    std::printf("Large pages active: %d (alloc=%llu MiB)\n\n", buf_lp ? 1 : 0, static_cast<unsigned long long>(lp_sz / (1024 * 1024)));

    const u32 rounds = 4; // 4 x 240 experts = 960 x 1.77 MB = 1.70 GB total read per test
    bench_replay<0, 0>("4K_scattered_noPF", buf_4k, scattered, q8.data(), rounds);
    bench_replay<1, 0>("4K_scattered_rowPFT0", buf_4k, scattered, q8.data(), rounds);
    bench_replay<256, 0>("4K_scattered_256B_T0", buf_4k, scattered, q8.data(), rounds);
    bench_replay<1024, 0>("4K_scattered_1KB_T0", buf_4k, scattered, q8.data(), rounds);
    bench_replay<2048, 0>("4K_scattered_2KB_T0", buf_4k, scattered, q8.data(), rounds);
    bench_replay<256, 1>("4K_scattered_256B_NTA", buf_4k, scattered, q8.data(), rounds);
    bench_replay<1024, 1>("4K_scattered_1KB_NTA", buf_4k, scattered, q8.data(), rounds);
    bench_replay<0, 0>("4K_contiguous_noPF", buf_4k, contiguous, q8.data(), rounds);
    bench_replay<1, 0>("4K_contiguous_rowPFT0", buf_4k, contiguous, q8.data(), rounds);
    if (buf_lp) {
        bench_replay<0, 0>("2M_scattered_noPF", buf_lp, scattered, q8.data(), rounds);
        bench_replay<1, 0>("2M_scattered_rowPFT0", buf_lp, scattered, q8.data(), rounds);
        bench_replay<1024, 0>("2M_scattered_1KB_T0", buf_lp, scattered, q8.data(), rounds);
        bench_replay<0, 0>("2M_contiguous_noPF", buf_lp, contiguous, q8.data(), rounds);
        VirtualFree(buf_lp, 0, MEM_RELEASE);
    }
    VirtualFree(buf_4k, 0, MEM_RELEASE);
    return 0;
}
