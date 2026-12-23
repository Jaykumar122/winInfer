// Owner: Agent B (GGUF, Tensor and Quantization)

#include "wininfer/quant/quant_decode.hpp"
#include "wininfer/quant/quant_types.hpp"
#include "wininfer/cpu/quant_types.hpp"

#include <array>
#include <bit>
#include <cstring>

namespace wininfer {

namespace {

inline u16 read_u16_le(const u8* p) noexcept {
    return static_cast<u16>(p[0]) | (static_cast<u16>(p[1]) << 8);
}

inline f32 read_f32_le(const u8* p) noexcept {
    u32 bits = 0;
    std::memcpy(&bits, p, sizeof(bits));
    return std::bit_cast<f32>(bits);
}

inline constexpr std::array<i8, 16> kIq4NlValues = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

void decode_q4_0_block(const u8* block, f32* dst) noexcept {
    const f32 d = f16_to_f32(read_u16_le(block));
    const u8* qs = block + 2;
    for (u32 j = 0; j < 16; ++j) {
        const i32 x0 = static_cast<i32>(qs[j] & 0x0Fu) - 8;
        const i32 x1 = static_cast<i32>(qs[j] >> 4) - 8;
        dst[j]      = static_cast<f32>(x0) * d;
        dst[j + 16] = static_cast<f32>(x1) * d;
    }
}

void decode_q4_1_block(const u8* block, f32* dst) noexcept {
    const f32 d = f16_to_f32(read_u16_le(block));
    const f32 m = f16_to_f32(read_u16_le(block + 2));
    const u8* qs = block + 4;
    for (u32 j = 0; j < 16; ++j) {
        const i32 x0 = static_cast<i32>(qs[j] & 0x0Fu);
        const i32 x1 = static_cast<i32>(qs[j] >> 4);
        dst[j]      = static_cast<f32>(x0) * d + m;
        dst[j + 16] = static_cast<f32>(x1) * d + m;
    }
}

void decode_q8_0_block(const u8* block, f32* dst) noexcept {
    const f32 d = f16_to_f32(read_u16_le(block));
    const i8* qs = reinterpret_cast<const i8*>(block + 2);
    for (u32 j = 0; j < 32; ++j) {
        dst[j] = static_cast<f32>(qs[j]) * d;
    }
}

inline void unpack_q4_k_scale_min(u32 idx, const u8* scales, u8& sc_out, u8& m_out) noexcept {
    if (idx < 4) {
        sc_out = static_cast<u8>(scales[idx] & 63u);
        m_out  = static_cast<u8>(scales[idx + 4] & 63u);
    } else {
        sc_out = static_cast<u8>((scales[idx + 4] & 0x0Fu) | ((scales[idx - 4] >> 6) << 4));
        m_out  = static_cast<u8>((scales[idx + 4] >> 4) | ((scales[idx] >> 6) << 4));
    }
}

void decode_q4_k_block(const u8* block, f32* dst) noexcept {
    const f32 d    = f16_to_f32(read_u16_le(block));
    const f32 dmin = f16_to_f32(read_u16_le(block + 2));
    const u8* scales = block + 4;
    const u8* qs     = block + 16;

    u32 is = 0;
    for (u32 chunk = 0; chunk < 4; ++chunk) {
        u8 sc1 = 0, m1_u8 = 0;
        u8 sc2 = 0, m2_u8 = 0;
        unpack_q4_k_scale_min(is, scales, sc1, m1_u8);
        unpack_q4_k_scale_min(is + 1, scales, sc2, m2_u8);

        const f32 d1 = d * static_cast<f32>(sc1);
        const f32 m1 = dmin * static_cast<f32>(m1_u8);
        const f32 d2 = d * static_cast<f32>(sc2);
        const f32 m2 = dmin * static_cast<f32>(m2_u8);

        const u8* q = qs + chunk * 32;
        f32* out = dst + chunk * 64;
        for (u32 l = 0; l < 32; ++l) {
            out[l]      = d1 * static_cast<f32>(q[l] & 0x0Fu) - m1;
            out[l + 32] = d2 * static_cast<f32>(q[l] >> 4) - m2;
        }
        is += 2;
    }
}

void decode_q6_k_block(const u8* block, f32* dst) noexcept {
    const u8* ql     = block;
    const u8* qh     = block + 128;
    const i8* scales = reinterpret_cast<const i8*>(block + 192);
    const f32 d      = f16_to_f32(read_u16_le(block + 208));

    for (u32 half = 0; half < 2; ++half) {
        const u8* ql_ptr = ql + half * 64;
        const u8* qh_ptr = qh + half * 32;
        const i8* sc_ptr = scales + half * 8;
        f32* out         = dst + half * 128;

        for (u32 l = 0; l < 32; ++l) {
            const u32 is = l / 16;
            const i32 q1 = static_cast<i32>((ql_ptr[l]      & 0x0Fu) | (((qh_ptr[l] >> 0) & 3u) << 4)) - 32;
            const i32 q2 = static_cast<i32>((ql_ptr[l + 32] & 0x0Fu) | (((qh_ptr[l] >> 2) & 3u) << 4)) - 32;
            const i32 q3 = static_cast<i32>((ql_ptr[l]      >> 4)    | (((qh_ptr[l] >> 4) & 3u) << 4)) - 32;
            const i32 q4 = static_cast<i32>((ql_ptr[l + 32] >> 4)    | (((qh_ptr[l] >> 6) & 3u) << 4)) - 32;

            out[l + 0]  = d * static_cast<f32>(sc_ptr[is + 0]) * static_cast<f32>(q1);
            out[l + 32] = d * static_cast<f32>(sc_ptr[is + 2]) * static_cast<f32>(q2);
            out[l + 64] = d * static_cast<f32>(sc_ptr[is + 4]) * static_cast<f32>(q3);
            out[l + 96] = d * static_cast<f32>(sc_ptr[is + 6]) * static_cast<f32>(q4);
        }
    }
}

// ── 2/3/5-bit K-quants and IQ4_XS (WinInfer reference decoders) ──────────────────────────────

// Q2_K (84 B / 256): scales[16] (lo nibble = scale, hi nibble = min), qs[64] (2-bit), d, dmin.
void decode_q2_k_block(const u8* block, f32* dst) noexcept {
    const u8* scales = block;
    const u8* q = block + 16;
    const f32 d = f16_to_f32(read_u16_le(block + 80));
    const f32 dmin = f16_to_f32(read_u16_le(block + 82));
    u32 is = 0;
    for (u32 half = 0; half < 2; ++half) {
        for (u32 shift = 0; shift < 8; shift += 2) {
            for (u32 part = 0; part < 2; ++part) {
                const u8 sc = scales[is++];
                const f32 dl = d * static_cast<f32>(sc & 0x0Fu);
                const f32 ml = dmin * static_cast<f32>(sc >> 4);
                for (u32 l = 0; l < 16; ++l) {
                    *dst++ = dl * static_cast<f32>((q[part * 16 + l] >> shift) & 3u) - ml;
                }
            }
        }
        q += 32;
    }
}

// Q3_K (110 B / 256): hmask[32], qs[64], scales[12] (6-bit, biased by 32), d.
void decode_q3_k_block(const u8* block, f32* dst) noexcept {
    const u8* hm = block;
    const u8* q = block + 32;
    const u8* packed = block + 96;
    const f32 d = f16_to_f32(read_u16_le(block + 108));
    i8 sc[16];
    cpu::unpack_q3_k_scales(packed, sc);
    u32 is = 0;
    u8 m = 1;
    for (u32 half = 0; half < 2; ++half) {
        for (u32 shift = 0; shift < 8; shift += 2) {
            for (u32 part = 0; part < 2; ++part) {
                const f32 dl = d * static_cast<f32>(sc[is++]);
                for (u32 l = 0; l < 16; ++l) {
                    const u32 idx = part * 16 + l;
                    const i32 v = static_cast<i32>((q[idx] >> shift) & 3u) - ((hm[idx] & m) ? 0 : 4);
                    *dst++ = dl * static_cast<f32>(v);
                }
            }
            m = static_cast<u8>(m << 1);
        }
        q += 32;
    }
}

// Q5_K (176 B / 256): d, dmin, scales[12] (Q4_K packing), qh[32] (5th bit), qs[128].
void decode_q5_k_block(const u8* block, f32* dst) noexcept {
    const f32 d = f16_to_f32(read_u16_le(block));
    const f32 dmin = f16_to_f32(read_u16_le(block + 2));
    const u8* scales = block + 4;
    const u8* qh = block + 16;
    const u8* ql = block + 48;
    u32 is = 0;
    u8 u1 = 1, u2 = 2;
    for (u32 chunk = 0; chunk < 4; ++chunk) {
        u8 sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
        unpack_q4_k_scale_min(is, scales, sc1, m1);
        unpack_q4_k_scale_min(is + 1, scales, sc2, m2);
        const f32 d1 = d * static_cast<f32>(sc1), mm1 = dmin * static_cast<f32>(m1);
        const f32 d2 = d * static_cast<f32>(sc2), mm2 = dmin * static_cast<f32>(m2);
        for (u32 l = 0; l < 32; ++l) {
            dst[l] = d1 * static_cast<f32>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - mm1;
        }
        for (u32 l = 0; l < 32; ++l) {
            dst[l + 32] = d2 * static_cast<f32>((ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u)) - mm2;
        }
        dst += 64;
        ql += 32;
        is += 2;
        u1 = static_cast<u8>(u1 << 2);
        u2 = static_cast<u8>(u2 << 2);
    }
}

// Q5_0 (22 B / 32): d, qh (32 high bits), qs[16]; values are 5-bit unsigned minus 16.
void decode_q5_0_block(const u8* block, f32* dst) noexcept {
    const f32 d = f16_to_f32(read_u16_le(block));
    u32 qh = 0;
    std::memcpy(&qh, block + 2, 4);
    const u8* qs = block + 6;
    for (u32 j = 0; j < 16; ++j) {
        const u32 h0 = ((qh >> j) & 1u) << 4;
        const u32 h1 = ((qh >> (j + 16)) & 1u) << 4;
        dst[j] = d * static_cast<f32>(static_cast<i32>((qs[j] & 0x0Fu) | h0) - 16);
        dst[j + 16] = d * static_cast<f32>(static_cast<i32>((qs[j] >> 4) | h1) - 16);
    }
}

// Q5_1 (24 B / 32): d, m, qh, qs[16]; value = q * d + m.
void decode_q5_1_block(const u8* block, f32* dst) noexcept {
    const f32 d = f16_to_f32(read_u16_le(block));
    const f32 m = f16_to_f32(read_u16_le(block + 2));
    u32 qh = 0;
    std::memcpy(&qh, block + 4, 4);
    const u8* qs = block + 8;
    for (u32 j = 0; j < 16; ++j) {
        const u32 h0 = ((qh >> j) & 1u) << 4;
        const u32 h1 = ((qh >> (j + 16)) & 1u) << 4;
        dst[j] = d * static_cast<f32>((qs[j] & 0x0Fu) | h0) + m;
        dst[j + 16] = d * static_cast<f32>((qs[j] >> 4) | h1) + m;
    }
}

// IQ4_XS (136 B / 256): d, scales_h (2 bits x 8), scales_l[4] (4 bits x 8), qs[128] indices
// into the same non-linear 16-entry table as IQ4_NL; each 32-element sub-block has a 6-bit
// scale biased by 32.
void decode_iq4_xs_block(const u8* block, f32* dst) noexcept {
    const f32 d = f16_to_f32(read_u16_le(block));
    const u16 scales_h = read_u16_le(block + 2);
    const u8* scales_l = block + 4;
    const u8* qs = block + 8;
    for (u32 ib = 0; ib < 8; ++ib) {
        const i32 ls = static_cast<i32>(((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        const f32 dl = d * static_cast<f32>(ls - 32);
        for (u32 j = 0; j < 16; ++j) {
            dst[j] = dl * static_cast<f32>(kIq4NlValues[qs[j] & 0x0Fu]);
            dst[j + 16] = dl * static_cast<f32>(kIq4NlValues[qs[j] >> 4]);
        }
        dst += 32;
        qs += 16;
    }
}

void decode_iq4_nl_block(const u8* block, f32* dst) noexcept {
    const f32 d = f16_to_f32(read_u16_le(block));
    const u8* qs = block + 2;
    for (u32 j = 0; j < 16; ++j) {
        dst[j]      = d * static_cast<f32>(kIq4NlValues[qs[j] & 0x0Fu]);
        dst[j + 16] = d * static_cast<f32>(kIq4NlValues[qs[j] >> 4]);
    }
}

}  // namespace

f32 f16_to_f32(u16 h) noexcept {
    const u32 sign = static_cast<u32>(h & 0x8000u) << 16;
    const u32 exp  = (h >> 10) & 0x1Fu;
    u32 mant       = h & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<f32>(sign);
        }
        // Subnormal: normalize mantissa
        u32 shift = 0;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            ++shift;
        }
        mant &= 0x03FFu;
        const u32 f32_exp = (127u - 14u - shift) << 23;
        return std::bit_cast<f32>(sign | f32_exp | (mant << 13));
    }

    if (exp == 0x1Fu) {
        // Inf or NaN
        const u32 f32_mant = (mant != 0) ? ((mant << 13) | 0x00400000u) : 0u;
        return std::bit_cast<f32>(sign | 0x7F800000u | f32_mant);
    }

    const u32 f32_exp  = (exp + (127u - 15u)) << 23;
    const u32 f32_mant = mant << 13;
    return std::bit_cast<f32>(sign | f32_exp | f32_mant);
}

u16 f32_to_f16(f32 f) noexcept {
    const u32 x    = std::bit_cast<u32>(f);
    const u16 sign = static_cast<u16>((x >> 16) & 0x8000u);
    const u32 exp  = (x >> 23) & 0xFFu;
    const u32 mant = x & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) {
            return static_cast<u16>(sign | 0x7C00u);
        }
        u16 nan_mant = static_cast<u16>(mant >> 13);
        if (nan_mant == 0) {
            nan_mant = 1u;
        }
        return static_cast<u16>(sign | 0x7C00u | nan_mant);
    }

    const i32 new_exp = static_cast<i32>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<u16>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign;
        }
        const u32 m = (mant | 0x00800000u) >> static_cast<u32>(1 - new_exp);
        const u32 round_bit = 0x00001000u;
        u32 rounded = m;
        if ((m & round_bit) != 0 && ((m & (round_bit - 1u)) != 0 || (m & (round_bit << 1)) != 0)) {
            rounded += round_bit << 1;
        }
        return static_cast<u16>(sign | (rounded >> 13));
    }

    // Round to nearest even
    const u32 round_mask = 0x00001FFFu;
    const u32 lsb_bit    = 0x00002000u;
    const u32 half_bit   = 0x00001000u;
    u32 rounded_mant     = mant;
    u32 exp_out          = static_cast<u32>(new_exp);

    const u32 rem = mant & round_mask;
    if (rem > half_bit || (rem == half_bit && (mant & lsb_bit) != 0)) {
        rounded_mant += lsb_bit;
        if ((rounded_mant & 0x00800000u) != 0) {
            rounded_mant = 0;
            ++exp_out;
            if (exp_out >= 31) {
                return static_cast<u16>(sign | 0x7C00u);
            }
        }
    }

    return static_cast<u16>(sign | (exp_out << 10) | (rounded_mant >> 13));
}

f32 bf16_to_f32(u16 b) noexcept {
    const u32 bits = static_cast<u32>(b) << 16;
    return std::bit_cast<f32>(bits);
}

u16 f32_to_bf16(f32 f) noexcept {
    const u32 x = std::bit_cast<u32>(f);
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN: force quiet NaN in bf16
        return static_cast<u16>((x >> 16) | 0x0040u);
    }
    const u32 lsb = (x >> 16) & 1u;
    const u32 rounding_bias = 0x7FFFu + lsb;
    return static_cast<u16>((x + rounding_bias) >> 16);
}

Status dequantize_row_to_f32(GGMLType type, const u8* src, f32* dst, u64 n_elements) {
    const QuantTypeTraits traits = get_quant_traits(type);
    if (!traits.decode_supported) {
        return Status::error(
            StatusCode::UnsupportedFormat,
            "Unsupported GGMLType for dequantization: " + std::string(ggml_type_name(type)));
    }
    if (n_elements == 0) {
        return Status::ok();
    }
    if (src == nullptr || dst == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null pointer passed to dequantize_row_to_f32");
    }
    if (n_elements % traits.block_size != 0) {
        return Status::error(
            StatusCode::InvalidArgument,
            "n_elements is not divisible by quantization block size");
    }

    const u64 n_blocks = n_elements / traits.block_size;

    switch (type) {
        case GGMLType::F32:
            for (u64 i = 0; i < n_elements; ++i) {
                dst[i] = read_f32_le(src + i * 4);
            }
            return Status::ok();

        case GGMLType::F16:
            for (u64 i = 0; i < n_elements; ++i) {
                dst[i] = f16_to_f32(read_u16_le(src + i * 2));
            }
            return Status::ok();

        case GGMLType::BF16:
            for (u64 i = 0; i < n_elements; ++i) {
                dst[i] = bf16_to_f32(read_u16_le(src + i * 2));
            }
            return Status::ok();

        case GGMLType::Q4_0:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q4_0_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q4_1:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q4_1_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q8_0:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q8_0_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q4_K:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q4_k_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q6_K:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q6_k_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::IQ4_NL:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_iq4_nl_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q2_K:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q2_k_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q3_K:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q3_k_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q5_K:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q5_k_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q5_0:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q5_0_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::Q5_1:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_q5_1_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        case GGMLType::IQ4_XS:
            for (u64 b = 0; b < n_blocks; ++b) {
                decode_iq4_xs_block(src + b * traits.type_size, dst + b * traits.block_size);
            }
            return Status::ok();

        default:
            return Status::error(
                StatusCode::UnsupportedFormat,
                "Unsupported GGMLType for dequantization: " + std::string(ggml_type_name(type)));
    }
}

Result<f32> vec_dot_ref_f32(GGMLType type, const u8* weights, const f32* x, u64 n_elements) {
    const QuantTypeTraits traits = get_quant_traits(type);
    if (!traits.decode_supported) {
        return Status::error(
            StatusCode::UnsupportedFormat,
            "Unsupported GGMLType for vec_dot_ref_f32: " + std::string(ggml_type_name(type)));
    }
    if (n_elements == 0) {
        return 0.0f;
    }
    if (weights == nullptr || x == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null pointer passed to vec_dot_ref_f32");
    }
    if (n_elements % traits.block_size != 0) {
        return Status::error(
            StatusCode::InvalidArgument,
            "n_elements is not divisible by quantization block size");
    }

    std::array<f32, 256> tmp{};
    f64 sum = 0.0;
    const u64 n_blocks = n_elements / traits.block_size;

    for (u64 b = 0; b < n_blocks; ++b) {
        const u8* w_blk = weights + b * traits.type_size;
        const f32* x_blk = x + b * traits.block_size;

        const Status st = dequantize_row_to_f32(type, w_blk, tmp.data(), traits.block_size);
        if (!st) {
            return st;
        }
        for (u32 i = 0; i < traits.block_size; ++i) {
            sum += static_cast<f64>(tmp[i]) * static_cast<f64>(x_blk[i]);
        }
    }

    return static_cast<f32>(sum);
}

}  // namespace wininfer
