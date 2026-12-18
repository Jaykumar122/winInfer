#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

void pin_thread(u32 cpu_idx) {
    SetThreadAffinityMask(GetCurrentThread(), 1ULL << cpu_idx);
}

bool try_enable_large_pages() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
        return false;
    }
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

f32 hsum_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    const __m128i s0 = _mm_add_epi32(lo, hi);
    const __m128i s1 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, _MM_SHUFFLE(1, 0, 3, 2)));
    const __m128i s2 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1)));
    return static_cast<f32>(_mm_cvtsi128_si32(s2));
}

inline void decode_q4k_scales_mins(const u8* sc, u8* out_s, u8* out_m) noexcept {
    for (int j = 0; j < 4; ++j) {
        out_s[j] = sc[j] & 63u;
        out_m[j] = sc[j + 4] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        out_s[j] = static_cast<u8>((sc[j + 4] & 0x0Fu) | ((sc[j - 4] >> 6) << 4));
        out_m[j] = static_cast<u8>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
    }
}

void dot_q4k_q8k_4rows(const u8* vx0, const u8* vx1, const u8* vx2, const u8* vx3,
                       const LocalBlockQ8K* y, u64 n,
                       f32& out0, f32& out1, f32& out2, f32& out3) noexcept {
    const u64 nb = n / kQK_K;
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const u8* rows[4] = {vx0, vx1, vx2, vx3};
    f32 sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (u64 b = 0; b < nb; ++b) {
        const f32 dy = y[b].d;
        const __m256i q8_lo_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + 0));
        const __m256i q8_hi_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + 32));
        const __m256i q8_lo_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + 64));
        const __m256i q8_hi_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + 96));
        const __m256i q8_lo_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + 128));
        const __m256i q8_hi_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + 160));
        const __m256i q8_lo_3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + 192));
        const __m256i q8_hi_3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs.data() + 224));
        const __m256i q8_lo[4] = {q8_lo_0, q8_lo_1, q8_lo_2, q8_lo_3};
        const __m256i q8_hi[4] = {q8_hi_0, q8_hi_1, q8_hi_2, q8_hi_3};

        for (int r = 0; r < 4; ++r) {
            const u8* blk = rows[r] + b * kQ4K_BlockBytes;
            u16 dh_u = 0, dm_u = 0;
            std::memcpy(&dh_u, blk, 2);
            std::memcpy(&dm_u, blk + 2, 2);
            const f32 d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dh_u)));
            const f32 dmin = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dm_u)));
            u8 sc[8]{}, mn[8]{};
            decode_q4k_scales_mins(blk + 4, sc, mn);

            i32 sum_min = 0;
            __m256i acc = _mm256_setzero_si256();
            const u8* qs = blk + 16;
            for (int g = 0; g < 4; ++g) {
                const __m256i q4_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + g * 32));
                const __m256i q4_lo = _mm256_and_si256(q4_raw, low_mask);
                const __m256i q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_raw, 4), low_mask);

                const __m256i p0 = _mm256_maddubs_epi16(q4_lo, q8_lo[g]);
                const __m256i p1 = _mm256_maddubs_epi16(q4_hi, q8_hi[g]);
                const __m256i vsc0 = _mm256_set1_epi16(static_cast<i16>(sc[g * 2]));
                const __m256i vsc1 = _mm256_set1_epi16(static_cast<i16>(sc[g * 2 + 1]));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p0, vsc0));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p1, vsc1));

                const i32 b0 = y[b].bsums[g * 4] + y[b].bsums[g * 4 + 1];
                const i32 b1 = y[b].bsums[g * 4 + 2] + y[b].bsums[g * 4 + 3];
                sum_min += static_cast<i32>(mn[g * 2]) * b0 + static_cast<i32>(mn[g * 2 + 1]) * b1;
            }
            sums[r] += d * dy * hsum_epi32(acc) - dmin * dy * static_cast<f32>(sum_min);
        }
    }
    out0 = sums[0]; out1 = sums[1]; out2 = sums[2]; out3 = sums[3];
}

template <int PF_MODE> // 0=none, 1=T0, 2=NTA
f64 run_dram_stream(const u8* buf, u64 size_bytes, u32 num_threads, bool phys_only, u32 iters) {
    std::atomic<u64> sink{0};
    const u64 chunk = size_bytes / num_threads;
    const f64 t0 = now_s();
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (u32 t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            if (phys_only) {
                // Ryzen 5 4600H logical CPUs: 0,2,4,6,8,10 are physical cores
                pin_thread((t * 2u) % 12u);
            } else {
                pin_thread(t % 12u);
            }
            const u8* start = buf + static_cast<u64>(t) * chunk;
            const u64 count = chunk;
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256();
            __m256i acc3 = _mm256_setzero_si256();
            for (u32 it = 0; it < iters; ++it) {
                for (u64 off = 0; off + 128 <= count; off += 128) {
                    if constexpr (PF_MODE == 1) {
                        _mm_prefetch(reinterpret_cast<const char*>(start + off + 512), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(start + off + 576), _MM_HINT_T0);
                    } else if constexpr (PF_MODE == 2) {
                        _mm_prefetch(reinterpret_cast<const char*>(start + off + 512), _MM_HINT_NTA);
                        _mm_prefetch(reinterpret_cast<const char*>(start + off + 576), _MM_HINT_NTA);
                    }
                    acc0 = _mm256_add_epi64(acc0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(start + off + 0)));
                    acc1 = _mm256_add_epi64(acc1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(start + off + 32)));
                    acc2 = _mm256_add_epi64(acc2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(start + off + 64)));
                    acc3 = _mm256_add_epi64(acc3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(start + off + 96)));
                }
            }
            const __m256i tot = _mm256_add_epi64(_mm256_add_epi64(acc0, acc1), _mm256_add_epi64(acc2, acc3));
            alignas(32) u64 tmp[4]{};
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), tot);
            sink.fetch_add(tmp[0] ^ tmp[1] ^ tmp[2] ^ tmp[3], std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();
    const f64 elapsed = now_s() - t0;
    const f64 total_gb = (static_cast<f64>(size_bytes) * static_cast<f64>(iters)) / 1e9;
    if (sink.load() == 0xFFFFFFFFFFFFFFFFULL) std::printf("sink\n");
    return total_gb / elapsed;
}

f64 run_compute_roof(const u8* w, u64 rows, u64 cols, const LocalBlockQ8K* q8, u32 num_threads, u32 iters, bool phys_only) {
    const u64 row_bytes = (cols / kQK_K) * kQ4K_BlockBytes;
    const u64 total_w_bytes = rows * row_bytes;
    std::atomic<u64> sink{0};
    const f64 t0 = now_s();
    std::vector<std::thread> threads;
    for (u32 t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            pin_thread(phys_only ? ((t * 2u) % 12u) : (t % 12u));
            f32 acc = 0.0f;
            for (u32 it = 0; it < iters; ++it) {
                for (u64 r = 0; r < rows; r += 4) {
                    const u8* base = w + r * row_bytes;
                    f32 o0 = 0, o1 = 0, o2 = 0, o3 = 0;
                    dot_q4k_q8k_4rows(base, base + row_bytes, base + 2 * row_bytes, base + 3 * row_bytes, q8, cols, o0, o1, o2, o3);
                    acc += o0 + o1 + o2 + o3;
                }
            }
            u32 bits = 0;
            std::memcpy(&bits, &acc, 4);
            sink.fetch_add(bits, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();
    const f64 elapsed = now_s() - t0;
    const f64 total_gb = (static_cast<f64>(total_w_bytes) * static_cast<f64>(iters) * static_cast<f64>(num_threads)) / 1e9;
    if (sink.load() == 0xFFFFFFFFFFFFFFFFULL) std::printf("sink\n");
    return total_gb / elapsed;
}

}  // namespace

int main() {
    constexpr u64 kBufBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB
    std::printf("=== WinInfer Campaign 052 Roofline Benchmark ===\n");

    const bool lp_priv = try_enable_large_pages();
    u8* buf = nullptr;
    bool using_large = false;
    if (lp_priv) {
        const SIZE_T lp_min = GetLargePageMinimum();
        if (lp_min > 0 && (kBufBytes % lp_min == 0)) {
            buf = static_cast<u8*>(VirtualAlloc(nullptr, kBufBytes, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE));
            using_large = (buf != nullptr);
        }
    }
    if (!buf) {
        buf = static_cast<u8*>(VirtualAlloc(nullptr, kBufBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    }
    if (!buf) {
        std::printf("ERROR: VirtualAlloc 4 GiB failed\n");
        return 1;
    }
    std::printf("4 GiB buffer allocated (large_pages_privilege=%d, large_pages_active=%d)\n",
                lp_priv ? 1 : 0, using_large ? 1 : 0);

    // Fault in all pages once
    for (u64 off = 0; off < kBufBytes; off += 4096) {
        buf[off] = static_cast<u8>(off >> 12);
    }

    std::printf("\n--- (1) DRAM Streaming Read Roof (4 GiB, 256-bit AVX2 loads, GB/s) ---\n");
    std::printf("%-4s | %-10s | %-10s | %-10s | %-10s\n", "T", "PhysNoPF", "PhysPFT0", "PhysPFNTA", "SMTNoPF");
    for (u32 t : {1u, 2u, 4u, 6u, 8u, 10u, 12u}) {
        const bool can_phys = (t <= 6u);
        const f64 p_no  = can_phys ? run_dram_stream<0>(buf, kBufBytes, t, true, 2) : 0.0;
        const f64 p_t0  = can_phys ? run_dram_stream<1>(buf, kBufBytes, t, true, 2) : 0.0;
        const f64 p_nta = can_phys ? run_dram_stream<2>(buf, kBufBytes, t, true, 2) : 0.0;
        const f64 s_no  = run_dram_stream<0>(buf, kBufBytes, t, false, 2);
        std::printf("%4u | %10.2f | %10.2f | %10.2f | %10.2f\n", t, p_no, p_t0, p_nta, s_no);
    }
    VirtualFree(buf, 0, MEM_RELEASE);

    // Also measure Default 4 KiB pages for direct comparison
    u8* def_buf = static_cast<u8*>(VirtualAlloc(nullptr, kBufBytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (def_buf) {
        for (u64 off = 0; off < kBufBytes; off += 4096) {
            def_buf[off] = static_cast<u8>(off >> 12);
        }
        std::printf("\n--- (1b) DRAM Streaming Read Roof (4 GiB, DEFAULT 4 KiB Pages, GB/s) ---\n");
        std::printf("%-4s | %-10s | %-10s | %-10s | %-10s\n", "T", "PhysNoPF", "PhysPFT0", "PhysPFNTA", "SMTNoPF");
        for (u32 t : {1u, 2u, 4u, 6u, 8u, 10u, 12u}) {
            const bool can_phys = (t <= 6u);
            const f64 p_no  = can_phys ? run_dram_stream<0>(def_buf, kBufBytes, t, true, 2) : 0.0;
            const f64 p_t0  = can_phys ? run_dram_stream<1>(def_buf, kBufBytes, t, true, 2) : 0.0;
            const f64 p_nta = can_phys ? run_dram_stream<2>(def_buf, kBufBytes, t, true, 2) : 0.0;
            const f64 s_no  = run_dram_stream<0>(def_buf, kBufBytes, t, false, 2);
            std::printf("%4u | %10.2f | %10.2f | %10.2f | %10.2f\n", t, p_no, p_t0, p_nta, s_no);
        }
        VirtualFree(def_buf, 0, MEM_RELEASE);
    }

    std::printf("\n--- (2) Q4_K x Q8_K Compute Roof (cache-resident expert matrix, GB/s) ---\n");
    // L2-resident slice: 224 rows x 2048 cols (252 KiB < 512 KiB L2/core!)
    // L3-resident full Gate matrix: 512 rows x 2048 cols (576 KiB < 8 MiB L3)
    const u64 cols = 2048;
    const u64 row_bytes = (cols / kQK_K) * kQ4K_BlockBytes;
    for (u64 rows : {224ULL, 512ULL}) {
        std::vector<u8> w(static_cast<size_t>(rows * row_bytes), 0x3A);
        std::vector<LocalBlockQ8K> q8(static_cast<size_t>(cols / kQK_K));
        for (auto& b : q8) {
            b.d = 0.01f;
            b.qs.fill(3);
            b.bsums.fill(48);
        }
        const f64 gbs_1t = run_compute_roof(w.data(), rows, cols, q8.data(), 1, 2000, true);
        const f64 gbs_6t = run_compute_roof(w.data(), rows, cols, q8.data(), 6, 2000, true);
        const f64 gbs_12t = run_compute_roof(w.data(), rows, cols, q8.data(), 12, 2000, false);
        std::printf("rows=%3llu (%3llu KiB) | 1T=%8.2f GB/s | 6T_phys=%8.2f GB/s | 12T_SMT=%8.2f GB/s\n",
                    static_cast<unsigned long long>(rows),
                    static_cast<unsigned long long>((rows * row_bytes) / 1024),
                    gbs_1t, gbs_6t, gbs_12t);
    }

    return 0;
}
