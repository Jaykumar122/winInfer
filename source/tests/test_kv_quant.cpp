// WinInfer KV Quantization Unit & Throughput Tests
// Owner: Agent C (WinInfer Campaign 008)

#include "wininfer/kv/kv_quant.hpp"
#include "test_assert.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace wininfer;
using namespace wininfer::kv;

void test_fp16_edge_cases() {
    // +0.0f and -0.0f
    WININFER_CHECK(f32_to_fp16(0.0f) == 0x0000u);
    WININFER_CHECK(f32_to_fp16(-0.0f) == 0x8000u);
    {
        const f32 p0 = fp16_to_f32(0x0000u);
        const f32 n0 = fp16_to_f32(0x8000u);
        u32 p0_bits = 0, n0_bits = 0;
        std::memcpy(&p0_bits, &p0, sizeof(u32));
        std::memcpy(&n0_bits, &n0, sizeof(u32));
        WININFER_CHECK(p0_bits == 0x00000000u);
        WININFER_CHECK(n0_bits == 0x80000000u);
    }

    // Exact normals
    WININFER_CHECK(f32_to_fp16(1.0f) == 0x3C00u);
    WININFER_CHECK(f32_to_fp16(-2.0f) == 0xC000u);
    WININFER_CHECK(fp16_to_f32(0x3C00u) == 1.0f);
    WININFER_CHECK(fp16_to_f32(0xC000u) == -2.0f);

    // Smallest fp16 subnormal: 2^-24 = 5.960464477539063e-8f -> 0x0001
    const f32 smallest_sub = std::ldexp(1.0f, -24);
    WININFER_CHECK(f32_to_fp16(smallest_sub) == 0x0001u);
    WININFER_CHECK(fp16_to_f32(0x0001u) == smallest_sub);

    // Largest fp16 subnormal: (1023/1024) * 2^-14 -> 0x03FF
    const f32 largest_sub = std::ldexp(1023.0f / 1024.0f, -14);
    WININFER_CHECK(f32_to_fp16(largest_sub) == 0x03FFu);
    WININFER_CHECK(fp16_to_f32(0x03FFu) == largest_sub);

    // Overflow -> +Inf / -Inf
    WININFER_CHECK(f32_to_fp16(70000.0f) == 0x7C00u);
    WININFER_CHECK(f32_to_fp16(-70000.0f) == 0xFC00u);
    WININFER_CHECK(std::isinf(fp16_to_f32(0x7C00u)) && fp16_to_f32(0x7C00u) > 0.0f);
    WININFER_CHECK(std::isinf(fp16_to_f32(0xFC00u)) && fp16_to_f32(0xFC00u) < 0.0f);

    // NaN preservation
    const f32 qnan = std::numeric_limits<f32>::quiet_NaN();
    const u16 h_nan = f32_to_fp16(qnan);
    WININFER_CHECK((h_nan & 0x7C00u) == 0x7C00u && (h_nan & 0x03FFu) != 0u);
    WININFER_CHECK(std::isnan(fp16_to_f32(h_nan)));
}

std::vector<f32> make_qwen4_kv_tensor(u32 token_count, u32 num_kv_heads, u32 head_dim) {
    const u64 total = static_cast<u64>(token_count) * num_kv_heads * head_dim;
    std::vector<f32> data(static_cast<size_t>(total), 0.0f);

    std::mt19937 rng(2026008u);
    std::normal_distribution<f32> norm_dist(0.0f, 0.75f);
    std::uniform_real_distribution<f32> small_dist(-1e-4f, 1e-4f);

    for (u32 t = 0; t < token_count; ++t) {
        for (u32 h = 0; h < num_kv_heads; ++h) {
            const u64 row_base = (static_cast<u64>(t) * num_kv_heads + h) * head_dim;
            // Make row 0 all zeros to exercise zero-row scale clamping
            if (t == 0 && h == 0) {
                continue;
            }
            // Make row 1 very small values
            if (t == 0 && h == 1) {
                for (u32 d = 0; d < head_dim; ++d) {
                    data[row_base + d] = small_dist(rng);
                }
                continue;
            }
            for (u32 d = 0; d < head_dim; ++d) {
                f32 v = norm_dist(rng);
                // Inject realistic outlier channels (e.g. RoPE / attention sink channels)
                if (d == 3 || d == 127) {
                    v *= 6.0f;
                }
                data[row_base + d] = v;
            }
        }
    }
    return data;
}

void test_roundtrip_and_throughput() {
    constexpr u32 kTokens = 64;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 256;
    const u64 elem_count = static_cast<u64>(kTokens) * kHeads * kHeadDim;
    const u32 raw_bytes = kv_compressed_bytes(kTokens, kHeads, kHeadDim, 0);
    WININFER_CHECK(raw_bytes == elem_count * sizeof(f32));

    const std::vector<f32> src = make_qwen4_kv_tensor(kTokens, kHeads, kHeadDim);
    std::vector<u8> encoded;
    std::vector<f32> decoded(static_cast<size_t>(elem_count), 0.0f);

    // 1. NoneF32
    {
        Status st = encode_kv_tensor(src.data(), kTokens, kHeads, kHeadDim, 0, encoded);
        WININFER_CHECK(st.is_ok());
        WININFER_CHECK(encoded.size() == raw_bytes);
        st = decode_kv_tensor(encoded.data(), static_cast<u32>(encoded.size()),
                              kTokens, kHeads, kHeadDim, 0, decoded.data());
        WININFER_CHECK(st.is_ok());
        const KvQuantErrorStats err = measure_kv_quant_error(src.data(), decoded.data(), elem_count);
        WININFER_CHECK(err.max_abs_err == 0.0f);
        WININFER_CHECK(err.rms_err == 0.0f);
        WININFER_CHECK(err.cosine_sim > 0.999999f);
    }

    // 2. Fp16
    {
        const u32 fp16_bytes = kv_compressed_bytes(kTokens, kHeads, kHeadDim, 1);
        WININFER_CHECK(fp16_bytes == elem_count * sizeof(u16));
        Status st = encode_kv_tensor(src.data(), kTokens, kHeads, kHeadDim, 1, encoded);
        WININFER_CHECK(st.is_ok());
        WININFER_CHECK(encoded.size() == fp16_bytes);
        st = decode_kv_tensor(encoded.data(), static_cast<u32>(encoded.size()),
                              kTokens, kHeads, kHeadDim, 1, decoded.data());
        WININFER_CHECK(st.is_ok());
        const KvQuantErrorStats err = measure_kv_quant_error(src.data(), decoded.data(), elem_count);
        WININFER_CHECK(err.max_abs_err < 1e-2f);
        WININFER_CHECK(err.cosine_sim > 0.9999f);
    }

    // 3. Int8
    {
        const u32 int8_bytes = kv_compressed_bytes(kTokens, kHeads, kHeadDim, 2);
        const u32 expected_int8 = (kTokens * kHeads) * 4u + static_cast<u32>(elem_count);
        WININFER_CHECK(int8_bytes == expected_int8);
        Status st = encode_kv_tensor(src.data(), kTokens, kHeads, kHeadDim, 2, encoded);
        WININFER_CHECK(st.is_ok());
        WININFER_CHECK(encoded.size() == int8_bytes);
        st = decode_kv_tensor(encoded.data(), static_cast<u32>(encoded.size()),
                              kTokens, kHeads, kHeadDim, 2, decoded.data());
        WININFER_CHECK(st.is_ok());
        const KvQuantErrorStats err = measure_kv_quant_error(src.data(), decoded.data(), elem_count);
        WININFER_CHECK(err.cosine_sim > 0.998f);
    }

    // Throughput benchmark across modes
    constexpr int kIters = 500;
    const f64 total_raw_mb = (static_cast<f64>(raw_bytes) * kIters) / (1024.0 * 1024.0);
    const char* mode_names[3] = {"NoneF32", "Fp16", "Int8"};

    std::cout << std::fixed << std::setprecision(2);
    for (int mode = 0; mode <= 2; ++mode) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            Status st = encode_kv_tensor(src.data(), kTokens, kHeads, kHeadDim, mode, encoded);
            WININFER_CHECK(st.is_ok());
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            Status st = decode_kv_tensor(encoded.data(), static_cast<u32>(encoded.size()),
                                         kTokens, kHeads, kHeadDim, mode, decoded.data());
            WININFER_CHECK(st.is_ok());
        }
        const auto t2 = std::chrono::steady_clock::now();

        const f64 enc_s = std::chrono::duration<f64>(t1 - t0).count();
        const f64 dec_s = std::chrono::duration<f64>(t2 - t1).count();
        const f64 ratio = static_cast<f64>(raw_bytes) / static_cast<f64>(encoded.size());
        const KvQuantErrorStats err = measure_kv_quant_error(src.data(), decoded.data(), elem_count);

        std::cout << "[KV Quant] mode=" << mode_names[mode]
                  << " ratio=" << ratio << "x"
                  << " enc=" << (total_raw_mb / enc_s) << " MB/s"
                  << " dec=" << (total_raw_mb / dec_s) << " MB/s"
                  << " max_abs=" << std::setprecision(6) << err.max_abs_err
                  << " cos_sim=" << err.cosine_sim
                  << std::setprecision(2) << "\n";
    }
}

void test_error_handling() {
    constexpr u32 kTokens = 4;
    constexpr u32 kHeads = 2;
    constexpr u32 kHeadDim = 16;
    const std::vector<f32> src(kTokens * kHeads * kHeadDim, 1.5f);
    std::vector<u8> encoded;
    std::vector<f32> decoded(src.size(), 0.0f);

    // Invalid compression mode
    WININFER_CHECK(kv_compressed_bytes(kTokens, kHeads, kHeadDim, 99) == 0u);
    WININFER_CHECK(!encode_kv_tensor(src.data(), kTokens, kHeads, kHeadDim, -1, encoded).is_ok());
    WININFER_CHECK(!decode_kv_tensor(encoded.data(), 100u, kTokens, kHeads, kHeadDim, 3, decoded.data()).is_ok());

    // Null pointers for non-empty tensor
    WININFER_CHECK(!encode_kv_tensor(nullptr, kTokens, kHeads, kHeadDim, 1, encoded).is_ok());

    // Truncated buffer checks for all 3 modes
    for (int mode = 0; mode <= 2; ++mode) {
        WININFER_CHECK(encode_kv_tensor(src.data(), kTokens, kHeads, kHeadDim, mode, encoded).is_ok());
        const u32 full_bytes = static_cast<u32>(encoded.size());
        WININFER_CHECK(full_bytes > 1u);
        const Status trunc_st = decode_kv_tensor(encoded.data(), full_bytes - 1u,
                                                 kTokens, kHeads, kHeadDim, mode, decoded.data());
        WININFER_CHECK(!trunc_st.is_ok());
        WININFER_CHECK(trunc_st.code() == StatusCode::BoundsError);
    }

    // Zero-dimension tensor succeeds cleanly
    WININFER_CHECK(kv_compressed_bytes(0, kHeads, kHeadDim, 1) == 0u);
    WININFER_CHECK(encode_kv_tensor(nullptr, 0, kHeads, kHeadDim, 1, encoded).is_ok());
    WININFER_CHECK(encoded.empty());
    WININFER_CHECK(decode_kv_tensor(nullptr, 0, 0, kHeads, kHeadDim, 1, nullptr).is_ok());
}

}  // namespace

int main() {
    test_fp16_edge_cases();
    test_roundtrip_and_throughput();
    test_error_handling();
    std::cout << "test_kv_quant: ALL PASSED\n";
    return 0;
}
