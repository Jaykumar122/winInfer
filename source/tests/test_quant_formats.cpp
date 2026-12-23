// Validates WinInfer's Q2_K/Q3_K/Q5_K/Q5_0/IQ4_XS reference decoders and the new AVX2 paths:
//  - Q2_K / Q3_K reference decode must agree with the existing AVX2 dot kernels,
//  - Q5_K / Q5_0 hand-built blocks must decode to the expected values,
//  - IQ4_XS AVX2 dot must agree with reference decode + scalar dot,
//  - gemv_quant_avx2 must accept the new formats.
#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/quant/quant_decode.hpp"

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
    return std::fabs(got - ref) / (std::max)(1e-3, std::fabs(ref));
}

double ref_dot(GGMLType t, const void* w, const f32* x, u64 n) {
    std::vector<f32> tmp(n);
    if (!dequantize_row_to_f32(t, static_cast<const u8*>(w), tmp.data(), n).is_ok()) return NAN;
    double s = 0.0;
    for (u64 i = 0; i < n; ++i) s += static_cast<double>(tmp[i]) * x[i];
    return s;
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<f32> act(-1.5f, 1.5f);
    std::uniform_real_distribution<f32> sc(0.01f, 0.25f);
    constexpr u64 kCols = 1024;
    std::vector<f32> x(kCols);
    for (auto& v : x) v = act(rng);

    // Q2_K / Q3_K: reference decoder vs existing AVX2 kernels
    {
        std::vector<BlockQ2_K> q2(kCols / kQK_K);
        for (auto& b : q2) {
            for (auto& s : b.scales) s = static_cast<u8>(byte(rng));
            for (auto& q : b.qs) q = static_cast<u8>(byte(rng));
            b.d = fp32_to_fp16(sc(rng));
            b.dmin = fp32_to_fp16(sc(rng));
        }
        const double r = ref_dot(GGMLType::Q2_K, q2.data(), x.data(), kCols);
        const double a = vec_dot_q2_k_f32_avx2(q2.data(), x.data(), kCols);
        // Element-exact check with one-hot activations (isolates layout from float rounding).
        f32 dec[256];
        if (!dequantize_row_to_f32(GGMLType::Q2_K, reinterpret_cast<const u8*>(q2.data()), dec, 256).is_ok()) return fail("Q2_K status");
        double max_diff = 0.0;
        for (u32 i = 0; i < 256; ++i) {
            std::vector<f32> e(256, 0.0f);
            e[i] = 1.0f;
            const double k = vec_dot_q2_k_f32_avx2(q2.data(), e.data(), 256);
            max_diff = (std::max)(max_diff, std::fabs(k - dec[i]));
        }
        if (max_diff > 1e-3) return fail("Q2_K element mismatch", max_diff, 0.0);
        if (!(rel_err(a, r) < 5e-3)) return fail("Q2_K decode vs AVX2", a, r);
    }
    {
        std::vector<BlockQ3_K> q3(kCols / kQK_K);
        for (auto& b : q3) {
            for (auto& h : b.hmask) h = static_cast<u8>(byte(rng));
            for (auto& q : b.qs) q = static_cast<u8>(byte(rng));
            for (auto& s : b.scales) s = static_cast<u8>(byte(rng));
            b.d = fp32_to_fp16(sc(rng));
        }
        const double r = ref_dot(GGMLType::Q3_K, q3.data(), x.data(), kCols);
        const double a = vec_dot_q3_k_f32_avx2(q3.data(), x.data(), kCols);
        if (!(rel_err(a, r) < 1e-3)) return fail("Q3_K decode vs AVX2", a, r);
    }

    // Q5_K: d=1, dmin=0, all sub-block scales = 1 -> value = low nibble + 16 * high bit.
    {
        BlockQ5_K b{};
        b.d = fp32_to_fp16(1.0f);
        b.dmin = fp32_to_fp16(0.0f);
        for (int i = 0; i < 4; ++i) b.scales[i] = 1;      // scales 0..3 = 1, mins 0..3 = 0
        for (int i = 8; i < 12; ++i) b.scales[i] = 1;     // scales 4..7 = 1, mins 4..7 = 0
        for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<u8>(byte(rng));
        for (int i = 0; i < 32; ++i) b.qh[i] = static_cast<u8>(byte(rng));
        f32 out[256];
        if (!dequantize_row_to_f32(GGMLType::Q5_K, reinterpret_cast<const u8*>(&b), out, 256).is_ok()) {
            return fail("Q5_K decode status");
        }
        for (u32 c = 0; c < 4; ++c) {
            for (u32 l = 0; l < 32; ++l) {
                const u8 q = b.qs[c * 32 + l];
                const f32 lo = static_cast<f32>((q & 0x0F) + (((b.qh[l] >> (2 * c)) & 1) ? 16 : 0));
                const f32 hi = static_cast<f32>((q >> 4) + (((b.qh[l] >> (2 * c + 1)) & 1) ? 16 : 0));
                if (out[c * 64 + l] != lo) return fail("Q5_K low", out[c * 64 + l], lo);
                if (out[c * 64 + 32 + l] != hi) return fail("Q5_K high", out[c * 64 + 32 + l], hi);
            }
        }
        // generic AVX2 path must match reference
        std::vector<f32> xx(256);
        for (auto& v : xx) v = act(rng);
        const double r = ref_dot(GGMLType::Q5_K, &b, xx.data(), 256);
        const double a = vec_dot_dequant_f32_avx2(kGGMLTypeQ5_K, &b, xx.data(), 256);
        if (!(rel_err(a, r) < 1e-4)) return fail("Q5_K generic dot", a, r);
    }

    // Q5_0: d=1 -> value = (nibble | bit<<4) - 16
    {
        BlockQ5_0 b{};
        b.d = fp32_to_fp16(1.0f);
        for (auto& q : b.qs) q = static_cast<u8>(byte(rng));
        for (auto& h : b.qh) h = static_cast<u8>(byte(rng));
        u32 qh = 0;
        std::memcpy(&qh, b.qh, 4);
        f32 out[32];
        if (!dequantize_row_to_f32(GGMLType::Q5_0, reinterpret_cast<const u8*>(&b), out, 32).is_ok()) {
            return fail("Q5_0 status");
        }
        for (u32 j = 0; j < 16; ++j) {
            const f32 e0 = static_cast<f32>(static_cast<int>((b.qs[j] & 0x0F) | (((qh >> j) & 1) << 4)) - 16);
            const f32 e1 = static_cast<f32>(static_cast<int>((b.qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) - 16);
            if (out[j] != e0 || out[j + 16] != e1) return fail("Q5_0 value", out[j], e0);
        }
    }

    // IQ4_XS: AVX2 vs reference
    {
        std::vector<BlockIQ4_XS> iq(kCols / kQK_K);
        for (auto& b : iq) {
            b.d = fp32_to_fp16(sc(rng));
            b.scales_h = static_cast<u16>(byte(rng) | (byte(rng) << 8));
            for (auto& s : b.scales_l) s = static_cast<u8>(byte(rng));
            for (auto& q : b.qs) q = static_cast<u8>(byte(rng));
        }
        const double r = ref_dot(GGMLType::IQ4_XS, iq.data(), x.data(), kCols);
        const double a = vec_dot_iq4_xs_f32_avx2(iq.data(), x.data(), kCols);
        if (!(rel_err(a, r) < 1e-4)) return fail("IQ4_XS AVX2 vs reference", a, r);

        // gemv dispatch accepts IQ4_XS / Q5_K rows
        ThreadPool pool(2, false);
        std::vector<f32> y(1, 0.0f);
        if (!gemv_quant_avx2(pool, kGGMLTypeIQ4_XS, reinterpret_cast<const u8*>(iq.data()), x.data(), y.data(), 1, kCols).is_ok()) {
            return fail("gemv IQ4_XS status");
        }
        if (!(rel_err(y[0], r) < 1e-4)) return fail("gemv IQ4_XS value", y[0], r);
    }

    if (ggml_row_bytes(kGGMLTypeQ5_K, 512) != 2 * 176) return fail("Q5_K row bytes");
    if (ggml_row_bytes(kGGMLTypeIQ4_XS, 512) != 2 * 136) return fail("IQ4_XS row bytes");
    std::printf("PASS: Q2_K/Q3_K/Q5_K/Q5_0/IQ4_XS decoders and AVX2 paths\n");
    return 0;
}
