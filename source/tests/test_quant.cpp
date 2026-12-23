// Owner: Agent B (GGUF, Tensor and Quantization)

#include "test_assert.hpp"
#include "wininfer/quant/quant_decode.hpp"
#include "wininfer/quant/quant_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace wininfer;

struct ErrorMetrics {
    f64 max_abs_err = 0.0;
    f64 max_rel_err = 0.0;
    f64 rms_err = 0.0;
};

ErrorMetrics compute_error_metrics(const std::vector<f64>& expected, const std::vector<f32>& actual) {
    WININFER_CHECK(expected.size() == actual.size());
    ErrorMetrics m;
    f64 sq_sum = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const f64 diff = std::abs(expected[i] - static_cast<f64>(actual[i]));
        m.max_abs_err = (std::max)(m.max_abs_err, diff);
        const f64 denom = (std::max)(std::abs(expected[i]), 1e-12);
        m.max_rel_err = (std::max)(m.max_rel_err, diff / denom);
        sq_sum += diff * diff;
    }
    m.rms_err = std::sqrt(sq_sum / static_cast<f64>(expected.size()));
    return m;
}

void write_u16_le(u8* dst, u16 v) {
    dst[0] = static_cast<u8>(v & 0xFFu);
    dst[1] = static_cast<u8>((v >> 8) & 0xFFu);
}

void test_quant_traits_and_unsupported() {
    WININFER_CHECK(quant_block_size(GGMLType::F32) == 1 && quant_type_size(GGMLType::F32) == 4);
    WININFER_CHECK(quant_block_size(GGMLType::F16) == 1 && quant_type_size(GGMLType::F16) == 2);
    WININFER_CHECK(quant_block_size(GGMLType::BF16) == 1 && quant_type_size(GGMLType::BF16) == 2);
    WININFER_CHECK(quant_block_size(GGMLType::Q4_0) == 32 && quant_type_size(GGMLType::Q4_0) == 18);
    WININFER_CHECK(quant_block_size(GGMLType::Q4_1) == 32 && quant_type_size(GGMLType::Q4_1) == 20);
    WININFER_CHECK(quant_block_size(GGMLType::Q8_0) == 32 && quant_type_size(GGMLType::Q8_0) == 34);
    WININFER_CHECK(quant_block_size(GGMLType::Q4_K) == 256 && quant_type_size(GGMLType::Q4_K) == 144);
    WININFER_CHECK(quant_block_size(GGMLType::Q6_K) == 256 && quant_type_size(GGMLType::Q6_K) == 210);
    WININFER_CHECK(quant_block_size(GGMLType::IQ4_NL) == 32 && quant_type_size(GGMLType::IQ4_NL) == 18);

    std::array<u8, 256> dummy_src{};
    std::array<f32, 256> dummy_dst{};
    std::array<f32, 256> dummy_x{};

    const GGMLType unsupported[] = {
        GGMLType::IQ3_S, GGMLType::IQ3_XXS, GGMLType::IQ2_XXS, GGMLType::I8, static_cast<GGMLType>(999)
    };
    for (GGMLType t : unsupported) {
        const Status st = dequantize_row_to_f32(t, dummy_src.data(), dummy_dst.data(), 256);
        WININFER_CHECK(!st.is_ok());
        WININFER_CHECK(st.code() == StatusCode::UnsupportedFormat);

        const Result<f32> dr = vec_dot_ref_f32(t, dummy_src.data(), dummy_x.data(), 256);
        WININFER_CHECK(!dr.is_ok());
        WININFER_CHECK(dr.status().code() == StatusCode::UnsupportedFormat);
    }

    // Misaligned element count
    const Status bad_n = dequantize_row_to_f32(GGMLType::Q4_0, dummy_src.data(), dummy_dst.data(), 31);
    WININFER_CHECK(!bad_n.is_ok());
    WININFER_CHECK(bad_n.code() == StatusCode::InvalidArgument);
}

void test_exact_block_decoding() {
    // F16 special values
    WININFER_CHECK(f16_to_f32(0x0000u) == 0.0f);
    WININFER_CHECK(std::signbit(f16_to_f32(0x8000u)));
    WININFER_CHECK(std::isinf(f16_to_f32(0x7C00u)) && f16_to_f32(0x7C00u) > 0.0f);
    WININFER_CHECK(std::isinf(f16_to_f32(0xFC00u)) && f16_to_f32(0xFC00u) < 0.0f);
    WININFER_CHECK(std::isnan(f16_to_f32(0x7E00u)));
    WININFER_CHECK(std::abs(f16_to_f32(0x0001u) - std::ldexp(1.0f, -24)) < 1e-12f);  // smallest subnormal

    // Q4_0 exact block: d = 0.5, low nibbles = 10 -> +2 -> 1.0, high nibbles = 6 -> -2 -> -1.0
    {
        std::array<u8, 18> blk{};
        write_u16_le(blk.data(), f32_to_f16(0.5f));
        for (int i = 0; i < 16; ++i) {
            blk[2 + i] = static_cast<u8>((6u << 4) | 10u);
        }
        std::array<f32, 32> out{};
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::Q4_0, blk.data(), out.data(), 32).is_ok());
        for (int i = 0; i < 16; ++i) {
            WININFER_CHECK(out[i] == 1.0f);
            WININFER_CHECK(out[i + 16] == -1.0f);
        }
    }

    // Q4_1 exact block: d = 0.25, m = -1.0, low = 8 -> 1.0, high = 12 -> 2.0
    {
        std::array<u8, 20> blk{};
        write_u16_le(blk.data(), f32_to_f16(0.25f));
        write_u16_le(blk.data() + 2, f32_to_f16(-1.0f));
        for (int i = 0; i < 16; ++i) {
            blk[4 + i] = static_cast<u8>((12u << 4) | 8u);
        }
        std::array<f32, 32> out{};
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::Q4_1, blk.data(), out.data(), 32).is_ok());
        for (int i = 0; i < 16; ++i) {
            WININFER_CHECK(out[i] == 1.0f);
            WININFER_CHECK(out[i + 16] == 2.0f);
        }
    }

    // IQ4_NL exact block: d = 0.5, index 0 (-127) and index 15 (+113)
    {
        std::array<u8, 18> blk{};
        write_u16_le(blk.data(), f32_to_f16(0.5f));
        for (int i = 0; i < 16; ++i) {
            blk[2 + i] = static_cast<u8>((15u << 4) | 0u);
        }
        std::array<f32, 32> out{};
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::IQ4_NL, blk.data(), out.data(), 32).is_ok());
        for (int i = 0; i < 16; ++i) {
            WININFER_CHECK(out[i] == -63.5f);
            WININFER_CHECK(out[i + 16] == 56.5f);
        }
    }

    // Q4_K exact block: d = 1.0, dmin = 0.5, all scales = 2, all mins = 1
    // First 4 scale/min bytes hold low 6 bits for idx 0..3; bytes 4..7 hold mins 0..3;
    // bytes 8..11 hold low 4 bits of scales 4..7 (low nibble) and mins 4..7 (high nibble).
    {
        std::array<u8, 144> blk{};
        write_u16_le(blk.data(), f32_to_f16(1.0f));
        write_u16_le(blk.data() + 2, f32_to_f16(0.5f));
        for (int j = 0; j < 4; ++j) {
            blk[4 + j]     = 2u;   // sc[0..3] = 2
            blk[4 + j + 4] = 1u;   // m[0..3] = 1
            blk[4 + j + 8] = 0x12; // sc[4..7] = 2 (low nibble), m[4..7] = 1 (high nibble)
        }
        for (int i = 0; i < 128; ++i) {
            blk[16 + i] = static_cast<u8>((5u << 4) | 3u);  // low = 3, high = 5
        }
        std::array<f32, 256> out{};
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::Q4_K, blk.data(), out.data(), 256).is_ok());
        for (int chunk = 0; chunk < 4; ++chunk) {
            for (int l = 0; l < 32; ++l) {
                WININFER_CHECK(out[chunk * 64 + l] == 5.5f);       // 1.0 * 2 * 3 - 0.5 * 1
                WININFER_CHECK(out[chunk * 64 + l + 32] == 9.5f);  // 1.0 * 2 * 5 - 0.5 * 1
            }
        }
    }

    // Q6_K exact block: d = 0.5, all scales = 2, all ql = 0x21 (low=1, high=2), all qh = 0b11100100 (q1:+0, q2:+16, q3:+32, q4:+48)
    {
        std::array<u8, 210> blk{};
        std::fill_n(blk.data(), 128, u8{0x21});
        std::fill_n(blk.data() + 128, 64, u8{0xE4});
        std::fill_n(blk.data() + 192, 16, u8{2});
        write_u16_le(blk.data() + 208, f32_to_f16(0.5f));

        std::array<f32, 256> out{};
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::Q6_K, blk.data(), out.data(), 256).is_ok());
        // q1 = (1 | 0) - 32 = -31 -> * 1.0 = -31
        // q2 = (1 | 16) - 32 = -15 -> * 1.0 = -15
        // q3 = (2 | 32) - 32 = +2  -> * 1.0 = +2
        // q4 = (2 | 48) - 32 = +18 -> * 1.0 = +18
        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; ++l) {
                WININFER_CHECK(out[half * 128 + l + 0] == -31.0f);
                WININFER_CHECK(out[half * 128 + l + 32] == -15.0f);
                WININFER_CHECK(out[half * 128 + l + 64] == 2.0f);
                WININFER_CHECK(out[half * 128 + l + 96] == 18.0f);
            }
        }
    }
}

void test_randomized_numerical_accuracy() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<f32> dist(-10.0f, 10.0f);

    const std::vector<f32> extremes = {
        0.0f, -0.0f, 1.0f, -1.0f, 1e-4f, -1e-4f, 65000.0f, -65000.0f
    };

    // F16 & BF16 randomized + extreme value error metrics
    {
        constexpr std::size_t n = 1024;
        std::vector<f32> input(n);
        for (std::size_t i = 0; i < n; ++i) {
            input[i] = (i < extremes.size()) ? extremes[i] : dist(rng);
        }

        std::vector<u8> f16_bytes(n * 2);
        std::vector<u8> bf16_bytes(n * 2);
        std::vector<f64> expected(n);
        for (std::size_t i = 0; i < n; ++i) {
            write_u16_le(&f16_bytes[i * 2], f32_to_f16(input[i]));
            write_u16_le(&bf16_bytes[i * 2], f32_to_bf16(input[i]));
            expected[i] = static_cast<f64>(input[i]);
        }

        std::vector<f32> out_f16(n);
        std::vector<f32> out_bf16(n);
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::F16, f16_bytes.data(), out_f16.data(), n).is_ok());
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::BF16, bf16_bytes.data(), out_bf16.data(), n).is_ok());

        const ErrorMetrics m16 = compute_error_metrics(expected, out_f16);
        const ErrorMetrics mb16 = compute_error_metrics(expected, out_bf16);
        WININFER_CHECK(m16.max_rel_err < 1e-3);
        WININFER_CHECK(mb16.max_rel_err < 1e-2);

        std::cout << "[test_quant] F16  max_abs=" << m16.max_abs_err
                  << " max_rel=" << m16.max_rel_err << " rms=" << m16.rms_err << "\n";
        std::cout << "[test_quant] BF16 max_abs=" << mb16.max_abs_err
                  << " max_rel=" << mb16.max_rel_err << " rms=" << mb16.rms_err << "\n";
    }

    // Randomized block-level consistency & vec_dot_ref_f32 check for Q8_0, Q4_0, Q4_K, Q6_K, IQ4_NL
    const GGMLType quant_types[] = {
        GGMLType::Q8_0, GGMLType::Q4_0, GGMLType::Q4_K, GGMLType::Q6_K, GGMLType::IQ4_NL
    };

    std::uniform_int_distribution<u32> byte_dist(0, 255);
    for (GGMLType t : quant_types) {
        const u32 bs = quant_block_size(t);
        const u32 ts = quant_type_size(t);
        const u64 n_blocks = 4;
        const u64 n_elem = n_blocks * bs;

        std::vector<u8> raw(n_blocks * ts);
        for (u64 b = 0; b < n_blocks; ++b) {
            for (u32 k = 0; k < ts; ++k) {
                raw[b * ts + k] = static_cast<u8>(byte_dist(rng));
            }
            // Ensure scale f16 fields are finite non-NaN values
            if (t == GGMLType::Q6_K) {
                write_u16_le(&raw[b * ts + 208], f32_to_f16(0.125f));
            } else {
                write_u16_le(&raw[b * ts], f32_to_f16(0.25f));
                if (t == GGMLType::Q4_K) {
                    write_u16_le(&raw[b * ts + 2], f32_to_f16(0.125f));
                }
            }
        }

        std::vector<f32> decoded(n_elem);
        WININFER_CHECK(dequantize_row_to_f32(t, raw.data(), decoded.data(), n_elem).is_ok());

        std::vector<f32> x(n_elem);
        std::vector<f64> expected_x_dot(1, 0.0);
        for (u64 i = 0; i < n_elem; ++i) {
            WININFER_CHECK(std::isfinite(decoded[i]));
            x[i] = dist(rng);
            expected_x_dot[0] += static_cast<f64>(decoded[i]) * static_cast<f64>(x[i]);
        }

        const Result<f32> dot_res = vec_dot_ref_f32(t, raw.data(), x.data(), n_elem);
        WININFER_CHECK(dot_res.is_ok());
        const ErrorMetrics dm = compute_error_metrics(expected_x_dot, {dot_res.value()});
        WININFER_CHECK(dm.max_rel_err < 1e-6);

        std::cout << "[test_quant] " << ggml_type_name(t)
                  << " vec_dot max_abs=" << dm.max_abs_err
                  << " max_rel=" << dm.max_rel_err
                  << " rms=" << dm.rms_err << "\n";
    }
}

}  // namespace

int main() {
    test_quant_traits_and_unsupported();
    test_exact_block_decoding();
    test_randomized_numerical_accuracy();
    std::cout << "[test_quant] All tests passed.\n";
    return 0;
}
