// WinInfer KV Cache Compression and Quantization
// Owner: Agent C (WinInfer Campaign 008)

#include "wininfer/kv/kv_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace wininfer::kv {

namespace {

constexpr f32 kMinInt8Scale = 1e-12f;

bool compute_kv_bytes_u64(u32 token_count,
                          u32 num_kv_heads,
                          u32 head_dim,
                          int compression_mode,
                          u64& out_bytes,
                          u64& out_rows,
                          u64& out_elems) noexcept {
    out_bytes = 0;
    out_rows = 0;
    out_elems = 0;

    if (!checked_mul_u64(static_cast<u64>(token_count), static_cast<u64>(num_kv_heads), out_rows)) {
        return false;
    }
    if (!checked_mul_u64(out_rows, static_cast<u64>(head_dim), out_elems)) {
        return false;
    }

    switch (compression_mode) {
        case static_cast<int>(KvCompressionMode::NoneF32):
            return checked_mul_u64(out_elems, sizeof(f32), out_bytes);
        case static_cast<int>(KvCompressionMode::Fp16):
            return checked_mul_u64(out_elems, sizeof(u16), out_bytes);
        case static_cast<int>(KvCompressionMode::Int8): {
            u64 scale_bytes = 0;
            if (!checked_mul_u64(out_rows, sizeof(f32), scale_bytes)) {
                return false;
            }
            return checked_add_u64(scale_bytes, out_elems, out_bytes);
        }
        default:
            return false;
    }
}

bool is_valid_mode(int compression_mode) noexcept {
    return compression_mode == static_cast<int>(KvCompressionMode::NoneF32) ||
           compression_mode == static_cast<int>(KvCompressionMode::Fp16) ||
           compression_mode == static_cast<int>(KvCompressionMode::Int8);
}

}  // namespace

u16 f32_to_fp16(f32 val) noexcept {
    u32 bits = 0;
    std::memcpy(&bits, &val, sizeof(u32));

    const u16 sign = static_cast<u16>((bits >> 16) & 0x8000u);
    const u32 exp = (bits >> 23) & 0xFFu;
    const u32 mant = bits & 0x7FFFFFu;

    // Inf or NaN
    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<u16>(sign | 0x7C00u);
        }
        // Quiet NaN preserving payload bits; ensure non-zero mantissa
        const u16 qnan_mant = static_cast<u16>((mant >> 13) | 0x0200u);
        return static_cast<u16>(sign | 0x7C00u | qnan_mant);
    }

    const i32 unbiased = static_cast<i32>(exp) - 127;

    // Overflow to Inf
    if (unbiased > 15) {
        return static_cast<u16>(sign | 0x7C00u);
    }

    // Normal fp16 range: unbiased in [-14, 15]
    if (unbiased >= -14) {
        u32 h_exp = static_cast<u32>(unbiased + 15);
        u32 h_mant = mant >> 13;
        const u32 round_bit = (mant >> 12) & 1u;
        const u32 sticky = (mant & 0xFFFu) != 0u ? 1u : 0u;
        if (round_bit != 0u && (sticky != 0u || (h_mant & 1u) != 0u)) {
            ++h_mant;
            if (h_mant == 0x400u) {
                h_mant = 0u;
                ++h_exp;
                if (h_exp >= 31u) {
                    return static_cast<u16>(sign | 0x7C00u);
                }
            }
        }
        return static_cast<u16>(sign | (h_exp << 10) | h_mant);
    }

    // Underflow to signed zero (also handles f32 zero and f32 subnormals)
    if (unbiased < -25) {
        return sign;
    }

    // Subnormal fp16: unbiased in [-25, -15]
    const u32 shift = static_cast<u32>(-14 - unbiased);  // 1..11
    const u32 total_shift = 13u + shift;                  // 14..24
    const u32 full_mant = 0x800000u | mant;
    u32 h_mant = full_mant >> total_shift;
    const u32 rem_mask = (1u << total_shift) - 1u;
    const u32 rem = full_mant & rem_mask;
    const u32 half = 1u << (total_shift - 1u);
    if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
        ++h_mant;
    }
    return static_cast<u16>(sign | h_mant);
}

f32 fp16_to_f32(u16 h) noexcept {
    const u32 sign = static_cast<u32>(h & 0x8000u) << 16;
    const u32 exp = static_cast<u32>((h >> 10) & 0x1Fu);
    u32 mant = static_cast<u32>(h & 0x3FFu);
    u32 bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Normalize fp16 subnormal
            u32 f_exp = 113u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1u;
                --f_exp;
            }
            mant &= 0x3FFu;
            bits = sign | (f_exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            bits = sign | 0x7F800000u;
        } else {
            bits = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        const u32 f_exp = exp + 112u;
        bits = sign | (f_exp << 23) | (mant << 13);
    }

    f32 out = 0.0f;
    std::memcpy(&out, &bits, sizeof(f32));
    return out;
}

u32 kv_compressed_bytes(u32 token_count, u32 num_kv_heads, u32 head_dim, int compression_mode) {
    u64 bytes = 0;
    u64 rows = 0;
    u64 elems = 0;
    if (!compute_kv_bytes_u64(token_count, num_kv_heads, head_dim, compression_mode, bytes, rows, elems)) {
        return 0u;
    }
    if (bytes > static_cast<u64>((std::numeric_limits<u32>::max)())) {
        return 0u;
    }
    return static_cast<u32>(bytes);
}

Status encode_kv_tensor(const f32* src,
                        u32 token_count,
                        u32 num_kv_heads,
                        u32 head_dim,
                        int compression_mode,
                        std::vector<u8>& dst) {
    if (!is_valid_mode(compression_mode)) {
        return Status::error(StatusCode::UnsupportedFormat, "Unsupported KV compression mode");
    }

    u64 bytes = 0;
    u64 rows = 0;
    u64 elems = 0;
    if (!compute_kv_bytes_u64(token_count, num_kv_heads, head_dim, compression_mode, bytes, rows, elems)) {
        return Status::error(StatusCode::BoundsError, "KV tensor dimensions overflow u64 byte size");
    }
    if (bytes > static_cast<u64>((std::numeric_limits<u32>::max)())) {
        return Status::error(StatusCode::BoundsError, "KV compressed byte size exceeds u32 max");
    }

    if (elems == 0u) {
        dst.clear();
        return Status::ok();
    }
    if (src == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null source pointer for non-empty KV tensor");
    }

    dst.resize(static_cast<size_t>(bytes));

    if (compression_mode == static_cast<int>(KvCompressionMode::NoneF32)) {
        std::memcpy(dst.data(), src, static_cast<size_t>(bytes));
        return Status::ok();
    }

    if (compression_mode == static_cast<int>(KvCompressionMode::Fp16)) {
        u8* out_ptr = dst.data();
        for (u64 i = 0; i < elems; ++i) {
            const u16 h = f32_to_fp16(src[i]);
            std::memcpy(out_ptr + i * sizeof(u16), &h, sizeof(u16));
        }
        return Status::ok();
    }

    // Int8 symmetric per-(token, kv_head) quantization
    u8* scales_ptr = dst.data();
    i8* data_ptr = reinterpret_cast<i8*>(dst.data() + rows * sizeof(f32));
    const u64 dim = static_cast<u64>(head_dim);

    for (u64 r = 0; r < rows; ++r) {
        const f32* row_src = src + r * dim;
        i8* row_dst = data_ptr + r * dim;

        f32 absmax = 0.0f;
        for (u64 d = 0; d < dim; ++d) {
            const f32 a = std::fabs(row_src[d]);
            if (a > absmax) {
                absmax = a;
            }
        }

        f32 scale = absmax / 127.0f;
        if (!(scale >= kMinInt8Scale)) {
            scale = kMinInt8Scale;
        }
        std::memcpy(scales_ptr + r * sizeof(f32), &scale, sizeof(f32));

        const f32 inv_scale = 1.0f / scale;
        for (u64 d = 0; d < dim; ++d) {
            const f32 q = std::nearbyint(row_src[d] * inv_scale);
            const f32 clamped = (std::max)(-127.0f, (std::min)(127.0f, q));
            row_dst[d] = static_cast<i8>(clamped);
        }
    }

    return Status::ok();
}

Status decode_kv_tensor(const u8* src,
                        u32 src_bytes,
                        u32 token_count,
                        u32 num_kv_heads,
                        u32 head_dim,
                        int compression_mode,
                        f32* dst) {
    if (!is_valid_mode(compression_mode)) {
        return Status::error(StatusCode::UnsupportedFormat, "Unsupported KV compression mode");
    }

    u64 expected_bytes = 0;
    u64 rows = 0;
    u64 elems = 0;
    if (!compute_kv_bytes_u64(token_count, num_kv_heads, head_dim, compression_mode, expected_bytes, rows, elems)) {
        return Status::error(StatusCode::BoundsError, "KV tensor dimensions overflow u64 byte size");
    }
    if (expected_bytes > static_cast<u64>((std::numeric_limits<u32>::max)())) {
        return Status::error(StatusCode::BoundsError, "KV compressed byte size exceeds u32 max");
    }

    if (static_cast<u64>(src_bytes) < expected_bytes) {
        return Status::error(StatusCode::BoundsError, "Truncated KV compressed buffer");
    }

    if (elems == 0u) {
        return Status::ok();
    }
    if (src == nullptr || dst == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null pointer passed to decode_kv_tensor");
    }

    if (compression_mode == static_cast<int>(KvCompressionMode::NoneF32)) {
        std::memcpy(dst, src, static_cast<size_t>(expected_bytes));
        return Status::ok();
    }

    if (compression_mode == static_cast<int>(KvCompressionMode::Fp16)) {
        for (u64 i = 0; i < elems; ++i) {
            u16 h = 0;
            std::memcpy(&h, src + i * sizeof(u16), sizeof(u16));
            dst[i] = fp16_to_f32(h);
        }
        return Status::ok();
    }

    // Int8 symmetric per-(token, kv_head) dequantization
    const u8* scales_ptr = src;
    const i8* data_ptr = reinterpret_cast<const i8*>(src + rows * sizeof(f32));
    const u64 dim = static_cast<u64>(head_dim);

    for (u64 r = 0; r < rows; ++r) {
        f32 scale = 0.0f;
        std::memcpy(&scale, scales_ptr + r * sizeof(f32), sizeof(f32));
        const i8* row_src = data_ptr + r * dim;
        f32* row_dst = dst + r * dim;

        for (u64 d = 0; d < dim; ++d) {
            row_dst[d] = static_cast<f32>(row_src[d]) * scale;
        }
    }

    return Status::ok();
}

KvQuantErrorStats measure_kv_quant_error(const f32* ref, const f32* approx, u64 count) {
    KvQuantErrorStats stats{};
    if (count == 0u || ref == nullptr || approx == nullptr) {
        return stats;
    }

    f64 max_abs = 0.0;
    f64 sum_sq_err = 0.0;
    f64 dot = 0.0;
    f64 norm_ref = 0.0;
    f64 norm_approx = 0.0;

    for (u64 i = 0; i < count; ++i) {
        const f64 r = static_cast<f64>(ref[i]);
        const f64 a = static_cast<f64>(approx[i]);
        const f64 diff = r - a;
        const f64 abs_diff = std::fabs(diff);
        if (abs_diff > max_abs) {
            max_abs = abs_diff;
        }
        sum_sq_err += diff * diff;
        dot += r * a;
        norm_ref += r * r;
        norm_approx += a * a;
    }

    stats.max_abs_err = static_cast<f32>(max_abs);
    stats.rms_err = static_cast<f32>(std::sqrt(sum_sq_err / static_cast<f64>(count)));

    const f64 denom = std::sqrt(norm_ref) * std::sqrt(norm_approx);
    if (denom > 0.0) {
        stats.cosine_sim = static_cast<f32>(dot / denom);
    } else {
        stats.cosine_sim = (norm_ref == 0.0 && norm_approx == 0.0) ? 1.0f : 0.0f;
    }

    return stats;
}

}  // namespace wininfer::kv
