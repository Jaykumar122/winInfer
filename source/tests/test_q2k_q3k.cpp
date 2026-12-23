#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/cpu/thread_pool.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace wininfer;
using namespace wininfer::cpu;

namespace {

int fail(const char* msg, double a = 0.0, double b = 0.0) {
    std::fprintf(stderr, "FAIL: %s (a=%g b=%g)\n", msg, a, b);
    return 1;
}

double rel_err(double got, double ref) {
    const double denom = (std::max)(1e-3, std::fabs(ref));
    return std::fabs(got - ref) / denom;
}

}  // namespace

int main() {
    static_assert(sizeof(BlockQ2_K) == 84);
    static_assert(sizeof(BlockQ3_K) == 110);
    if (ggml_row_bytes(kGGMLTypeQ2_K, 2048) != 8 * 84) return fail("Q2_K row bytes");
    if (ggml_row_bytes(kGGMLTypeQ3_K, 2048) != 8 * 110) return fail("Q3_K row bytes");

    constexpr u64 kCols = 2048;
    constexpr u64 kBlocks = kCols / kQK_K;
    constexpr u64 kRows = 256;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<f32> act_dist(-1.5f, 1.5f);
    std::uniform_real_distribution<f32> scale_dist(0.01f, 0.25f);

    std::vector<BlockQ2_K> q2_w(kRows * kBlocks);
    std::vector<BlockQ3_K> q3_w(kRows * kBlocks);
    std::vector<BlockQ4_K> q4_w(kRows * kBlocks);
    std::vector<f32> x(kCols);
    for (auto& v : x) v = act_dist(rng);

    for (auto& blk : q2_w) {
        for (int i = 0; i < 16; ++i) blk.scales[i] = static_cast<u8>(byte_dist(rng));
        for (int i = 0; i < 64; ++i) blk.qs[i] = static_cast<u8>(byte_dist(rng));
        blk.d = fp32_to_fp16(scale_dist(rng));
        blk.dmin = fp32_to_fp16(scale_dist(rng));
    }
    for (auto& blk : q3_w) {
        for (int i = 0; i < 32; ++i) blk.hmask[i] = static_cast<u8>(byte_dist(rng));
        for (int i = 0; i < 64; ++i) blk.qs[i] = static_cast<u8>(byte_dist(rng));
        for (int i = 0; i < 12; ++i) blk.scales[i] = static_cast<u8>(byte_dist(rng));
        blk.d = fp32_to_fp16(scale_dist(rng));
    }
    for (auto& blk : q4_w) {
        for (int i = 0; i < 12; ++i) blk.scales[i] = static_cast<u8>(byte_dist(rng));
        for (int i = 0; i < 128; ++i) blk.qs[i] = static_cast<u8>(byte_dist(rng));
        blk.d = fp32_to_fp16(scale_dist(rng));
        blk.dmin = fp32_to_fp16(scale_dist(rng));
    }

    // 1. Parity: Q2_K and Q3_K AVX2 (via Q8_K integer path) vs scalar FP32 ref.
    std::vector<QuantizedQ8KBlock> q8k(kBlocks);
    quantize_row_q8_k_avx2(x.data(), q8k.data(), kCols);

    double max_rel_q2 = 0.0, max_rel_q3 = 0.0;
    double dot_q2_a = 0.0, dot_q2_r = 0.0, dot_q2_ar = 0.0;
    double dot_q3_a = 0.0, dot_q3_r = 0.0, dot_q3_ar = 0.0;
    for (u64 r = 0; r < 32; ++r) {
        const f32 r2 = vec_dot_q2_k_f32_ref(q2_w.data() + r * kBlocks, x.data(), kCols);
        const f32 a2 = vec_dot_q2_k_q8_k_avx2(q2_w.data() + r * kBlocks, q8k.data(), kCols);
        const f32 f2 = vec_dot_q2_k_f32_avx2(q2_w.data() + r * kBlocks, x.data(), kCols);
        if (std::fabs(a2 - f2) > 1e-4f) return fail("Q2_K f32 vs q8k mismatch", a2, f2);
        max_rel_q2 = (std::max)(max_rel_q2, rel_err(a2, r2));
        dot_q2_a += static_cast<double>(a2) * a2;
        dot_q2_r += static_cast<double>(r2) * r2;
        dot_q2_ar += static_cast<double>(a2) * r2;

        const f32 r3 = vec_dot_q3_k_f32_ref(q3_w.data() + r * kBlocks, x.data(), kCols);
        const f32 a3 = vec_dot_q3_k_q8_k_avx2(q3_w.data() + r * kBlocks, q8k.data(), kCols);
        const f32 f3 = vec_dot_q3_k_f32_avx2(q3_w.data() + r * kBlocks, x.data(), kCols);
        if (std::fabs(a3 - f3) > 1e-4f) return fail("Q3_K f32 vs q8k mismatch", a3, f3);
        max_rel_q3 = (std::max)(max_rel_q3, rel_err(a3, r3));
        dot_q3_a += static_cast<double>(a3) * a3;
        dot_q3_r += static_cast<double>(r3) * r3;
        dot_q3_ar += static_cast<double>(a3) * r3;
    }

    const double cos_q2 = dot_q2_ar / std::sqrt(dot_q2_a * dot_q2_r);
    const double cos_q3 = dot_q3_ar / std::sqrt(dot_q3_a * dot_q3_r);
    std::printf("Q2_K vs FP32 ref: cos=%.6f max_rel_near0=%.5f\n", cos_q2, max_rel_q2);
    std::printf("Q3_K vs FP32 ref: cos=%.6f max_rel_near0=%.5f\n", cos_q3, max_rel_q3);
    if (cos_q2 < 0.9999) return fail("Q2_K cosine parity failed", cos_q2, 0.9999);
    if (cos_q3 < 0.9999) return fail("Q3_K cosine parity failed", cos_q3, 0.9999);

    // Exact dequantized Q8_K parity check (must match scalar FP32 ref of Q8_K activations to ~1e-3!)
    std::vector<f32> x_deq(kCols);
    for (u64 b = 0; b < kBlocks; ++b) {
        for (u64 i = 0; i < kQK_K; ++i) {
            x_deq[b * kQK_K + i] = q8k[b].d * static_cast<f32>(q8k[b].qs[i]);
        }
    }
    double max_abs_q2_deq = 0.0, max_abs_q3_deq = 0.0;
    for (u64 r = 0; r < 32; ++r) {
        const f32 r2d = vec_dot_q2_k_f32_ref(q2_w.data() + r * kBlocks, x_deq.data(), kCols);
        const f32 a2  = vec_dot_q2_k_q8_k_avx2(q2_w.data() + r * kBlocks, q8k.data(), kCols);
        const f32 r3d = vec_dot_q3_k_f32_ref(q3_w.data() + r * kBlocks, x_deq.data(), kCols);
        const f32 a3  = vec_dot_q3_k_q8_k_avx2(q3_w.data() + r * kBlocks, q8k.data(), kCols);
        max_abs_q2_deq = (std::max)(max_abs_q2_deq, static_cast<double>(std::fabs(a2 - r2d)));
        max_abs_q3_deq = (std::max)(max_abs_q3_deq, static_cast<double>(std::fabs(a3 - r3d)));
    }
    std::printf("EXACT Q8_K parity: Q2_K max_abs=%.6f  Q3_K max_abs=%.6f\n", max_abs_q2_deq, max_abs_q3_deq);
    if (max_abs_q2_deq > 1e-3) return fail("Q2_K exact Q8_K mismatch", max_abs_q2_deq, 1e-3);
    if (max_abs_q3_deq > 1e-3) return fail("Q3_K exact Q8_K mismatch", max_abs_q3_deq, 1e-3);

    // 2. gemv_quant_avx2 + gemm_quant_avx2 multi-row/multi-token tests
    ThreadPool pool(6);
    std::vector<f32> y2(kRows), y3(kRows), y4(kRows);
    if (!gemv_quant_avx2(pool, kGGMLTypeQ2_K, reinterpret_cast<const u8*>(q2_w.data()), x.data(), y2.data(), kRows, kCols).is_ok())
        return fail("gemv Q2_K failed");
    if (!gemv_quant_avx2(pool, kGGMLTypeQ3_K, reinterpret_cast<const u8*>(q3_w.data()), x.data(), y3.data(), kRows, kCols).is_ok())
        return fail("gemv Q3_K failed");
    if (!gemv_quant_avx2(pool, kGGMLTypeQ4_K, reinterpret_cast<const u8*>(q4_w.data()), x.data(), y4.data(), kRows, kCols).is_ok())
        return fail("gemv Q4_K failed");

    // Verify 4-row tiled output matches single-row output
    for (u64 r = 0; r < kRows; r += 37) {
        const f32 s2 = vec_dot_q2_k_q8_k_avx2(q2_w.data() + r * kBlocks, q8k.data(), kCols);
        const f32 s3 = vec_dot_q3_k_q8_k_avx2(q3_w.data() + r * kBlocks, q8k.data(), kCols);
        if (std::fabs(y2[r] - s2) > 1e-4f) return fail("Q2_K 4rows mismatch", y2[r], s2);
        if (std::fabs(y3[r] - s3) > 1e-4f) return fail("Q3_K 4rows mismatch", y3[r], s3);
    }

    // Check gemm_quant_avx2 (M=2)
    std::vector<f32> xb(2 * kCols);
    std::memcpy(xb.data(), x.data(), kCols * sizeof(f32));
    std::memcpy(xb.data() + kCols, x.data(), kCols * sizeof(f32));
    std::vector<f32> yb2(2 * kRows), yb3(2 * kRows);
    if (!gemm_quant_avx2(pool, kGGMLTypeQ2_K, reinterpret_cast<const u8*>(q2_w.data()), xb.data(), yb2.data(), 2, kRows, kCols).is_ok())
        return fail("gemm Q2_K failed");
    if (!gemm_quant_avx2(pool, kGGMLTypeQ3_K, reinterpret_cast<const u8*>(q3_w.data()), xb.data(), yb3.data(), 2, kRows, kCols).is_ok())
        return fail("gemm Q3_K failed");
    if (std::fabs(yb2[0] - y2[0]) > 1e-4f || std::fabs(yb3[0] - y3[0]) > 1e-4f)
        return fail("gemm M=2 mismatch");

    // 3. Relative timing (bytes & ms for 200x GEMV on 6T)
    auto bench = [&](const char* name, u32 type, const u8* w, f32* y, u64 bytes) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) {
            (void)gemv_quant_avx2(pool, type, w, x.data(), y, kRows, kCols);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double gbps = (static_cast<double>(bytes) * 200.0) / (ms * 1e6);
        std::printf("BENCH %s: %.2f ms (%.2f GB/s, %.1f KiB)\n", name, ms, gbps, static_cast<double>(bytes) / 1024.0);
        return ms;
    };
    const double ms2 = bench("Q2_K", kGGMLTypeQ2_K, reinterpret_cast<const u8*>(q2_w.data()), y2.data(), q2_w.size() * sizeof(BlockQ2_K));
    const double ms3 = bench("Q3_K", kGGMLTypeQ3_K, reinterpret_cast<const u8*>(q3_w.data()), y3.data(), q3_w.size() * sizeof(BlockQ3_K));
    const double ms4 = bench("Q4_K", kGGMLTypeQ4_K, reinterpret_cast<const u8*>(q4_w.data()), y4.data(), q4_w.size() * sizeof(BlockQ4_K));
    std::printf("Speedup vs Q4_K (bytes-only ratio Q2=%.2fx Q3=%.2fx; measured Q2=%.2fx Q3=%.2fx)\n",
                144.0 / 84.0, 144.0 / 110.0, ms4 / ms2, ms4 / ms3);
    std::printf("PASS: test_q2k_q3k\n");
    return 0;
}
