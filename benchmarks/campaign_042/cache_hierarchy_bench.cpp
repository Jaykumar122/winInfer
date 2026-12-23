#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

static double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static double bench_seq_read_avx2(const float* buf, size_t n_floats, int threads, int iters) {
    volatile float sink = 0.0f;
    auto run_once = [&]() {
        std::vector<std::thread> ts;
        std::vector<float> partial(threads, 0.0f);
        size_t chunk = (n_floats / threads) & ~size_t(31);
        for (int t = 0; t < threads; ++t) {
            ts.emplace_back([&, t]() {
                const float* p = buf + t * chunk;
                size_t len = (t + 1 == threads) ? (n_floats - t * chunk) : chunk;
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                for (int it = 0; it < iters; ++it) {
                    size_t i = 0;
                    for (; i + 32 <= len; i += 32) {
                        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p + i + 0));
                        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p + i + 8));
                        a2 = _mm256_add_ps(a2, _mm256_loadu_ps(p + i + 16));
                        a3 = _mm256_add_ps(a3, _mm256_loadu_ps(p + i + 24));
                    }
                }
                __m256 sum = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
                alignas(32) float tmp[8];
                _mm256_store_ps(tmp, sum);
                partial[t] = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
            });
        }
        for (auto& th : ts) th.join();
        float s = 0.0f;
        for (float v : partial) s += v;
        sink = s;
    };
    run_once();
    double t0 = now_sec();
    run_once();
    double dt = now_sec() - t0;
    double bytes = double(n_floats) * sizeof(float) * double(iters);
    return (bytes / 1e9) / dt;
}

static double bench_stream_copy(const float* src, float* dst, size_t n_floats, int threads, int iters) {
    auto run_once = [&]() {
        std::vector<std::thread> ts;
        size_t chunk = (n_floats / threads) & ~size_t(31);
        for (int t = 0; t < threads; ++t) {
            ts.emplace_back([&, t]() {
                const float* s = src + t * chunk;
                float* d = dst + t * chunk;
                size_t len = (t + 1 == threads) ? (n_floats - t * chunk) : chunk;
                for (int it = 0; it < iters; ++it) {
                    for (size_t i = 0; i + 32 <= len; i += 32) {
                        _mm256_storeu_ps(d + i + 0, _mm256_loadu_ps(s + i + 0));
                        _mm256_storeu_ps(d + i + 8, _mm256_loadu_ps(s + i + 8));
                        _mm256_storeu_ps(d + i + 16, _mm256_loadu_ps(s + i + 16));
                        _mm256_storeu_ps(d + i + 24, _mm256_loadu_ps(s + i + 24));
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
    };
    run_once();
    double t0 = now_sec();
    run_once();
    double dt = now_sec() - t0;
    // 1 read + 1 write = 2 * n_floats * 4 bytes
    double bytes = 2.0 * double(n_floats) * sizeof(float) * double(iters);
    return (bytes / 1e9) / dt;
}

static double bench_strided_read(const uint8_t* buf, size_t bytes_sz, size_t stride, int threads, int iters) {
    volatile uint64_t sink = 0;
    auto run_once = [&]() {
        std::vector<std::thread> ts;
        std::vector<uint64_t> partial(threads, 0);
        size_t chunk = (bytes_sz / threads) & ~size_t(63);
        for (int t = 0; t < threads; ++t) {
            ts.emplace_back([&, t]() {
                const uint8_t* p = buf + t * chunk;
                size_t len = (t + 1 == threads) ? (bytes_sz - t * chunk) : chunk;
                uint64_t acc = 0;
                for (int it = 0; it < iters; ++it) {
                    for (size_t i = 0; i + 8 <= len; i += stride) {
                        acc += *reinterpret_cast<const uint64_t*>(p + i);
                    }
                }
                partial[t] = acc;
            });
        }
        for (auto& th : ts) th.join();
        uint64_t s = 0;
        for (auto v : partial) s += v;
        sink = s;
    };
    run_once();
    double t0 = now_sec();
    run_once();
    double dt = now_sec() - t0;
    double lines = double(bytes_sz / stride) * double(iters);
    double cacheline_bytes = lines * 64.0;
    return (cacheline_bytes / 1e9) / dt;
}

static double bench_ptr_chase_ns(size_t bytes_sz, size_t steps) {
    size_t n_nodes = bytes_sz / 64;
    if (n_nodes < 16) n_nodes = 16;
    std::vector<uint32_t> perm(n_nodes);
    std::iota(perm.begin(), perm.end(), 0u);
    std::mt19937 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<uint32_t> next_idx(n_nodes * 16, 0u);
    for (size_t i = 0; i < n_nodes; ++i) {
        next_idx[perm[i] * 16] = perm[(i + 1) % n_nodes] * 16;
    }
    uint32_t cur = 0;
    for (size_t i = 0; i < 10000; ++i) cur = next_idx[cur];
    double t0 = now_sec();
    for (size_t i = 0; i < steps; ++i) {
        cur = next_idx[cur];
    }
    double dt = now_sec() - t0;
    volatile uint32_t keep = cur;
    (void)keep;
    return (dt * 1e9) / double(steps);
}

int main() {
    struct Case { const char* name; size_t bytes; int iters; size_t chase_steps; };
    Case cases[] = {
        {"16 KiB (L1)",    16ull * 1024,          200000, 10000000},
        {"256 KiB (L2)",   256ull * 1024,         20000,  5000000},
        {"2 MiB (L3-CCX)", 2ull * 1024 * 1024,    2000,   3000000},
        {"8 MiB (L3-tot)", 8ull * 1024 * 1024,    500,    2000000},
        {"64 MiB (DRAM)",  64ull * 1024 * 1024,   40,     1000000},
        {"256 MiB (DRAM)", 256ull * 1024 * 1024,  12,     1000000},
    };
    std::vector<float> src(256ull * 1024 * 1024 / 4, 1.0f);
    std::vector<float> dst(256ull * 1024 * 1024 / 4, 0.0f);

    std::printf("%-16s | %9s %9s | %9s %9s | %9s %9s | %8s\n",
        "WorkingSet", "SeqRd-1T", "SeqRd-6T", "Copy-1T", "Copy-6T", "Str64-6T", "Str256-6T", "RandLat");
    std::printf("------------------------------------------------------------------------------------------------\n");
    for (const auto& c : cases) {
        size_t nf = c.bytes / 4;
        double r1 = bench_seq_read_avx2(src.data(), nf, 1, c.iters);
        double r6 = bench_seq_read_avx2(src.data(), nf, 6, c.iters);
        double c1 = bench_stream_copy(src.data(), dst.data(), nf, 1, c.iters);
        double c6 = bench_stream_copy(src.data(), dst.data(), nf, 6, c.iters);
        double s64 = bench_strided_read(reinterpret_cast<const uint8_t*>(src.data()), c.bytes, 64, 6, c.iters);
        double s256 = bench_strided_read(reinterpret_cast<const uint8_t*>(src.data()), c.bytes, 256, 6, c.iters);
        double lat = bench_ptr_chase_ns(c.bytes, c.chase_steps);
        std::printf("%-16s | %7.2fGB %7.2fGB | %7.2fGB %7.2fGB | %7.2fGB %7.2fGB | %6.2fns\n",
            c.name, r1, r6, c1, c6, s64, s256, lat);
    }
    return 0;
}
