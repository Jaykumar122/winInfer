#pragma once
// Owner: Agent C (CPU TurboCore)

#include "wininfer/core/types.hpp"

#include <array>
#include <cstring>

namespace wininfer::cpu {

// GGML type IDs matching GGUF specification
inline constexpr u32 kGGMLTypeF32    = 0;
inline constexpr u32 kGGMLTypeF16    = 1;
inline constexpr u32 kGGMLTypeQ4_0   = 2;
inline constexpr u32 kGGMLTypeQ8_0   = 8;
inline constexpr u32 kGGMLTypeQ2_K   = 10;
inline constexpr u32 kGGMLTypeQ3_K   = 11;
inline constexpr u32 kGGMLTypeQ4_K   = 12;
inline constexpr u32 kGGMLTypeQ6_K   = 14;
inline constexpr u32 kGGMLTypeIQ4_NL = 20;
inline constexpr u32 kGGMLTypeBF16   = 30;
inline constexpr u32 kGGMLTypeQ5_0   = 6;
inline constexpr u32 kGGMLTypeQ5_1   = 7;
inline constexpr u32 kGGMLTypeQ5_K   = 13;
inline constexpr u32 kGGMLTypeIQ4_XS = 23;

inline constexpr u64 kQK4_0   = 32;
inline constexpr u64 kQK8_0   = 32;
inline constexpr u64 kQK_K    = 256;
inline constexpr u64 kQK4_NL  = 32;

struct BlockQ4_0 {
    u16 d;              // fp16 scale
    u8 qs[kQK4_0 / 2];  // 16 bytes = 32 4-bit unsigned quants (biased by +8)
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

struct BlockQ8_0 {
    u16 d;          // fp16 scale
    i8 qs[kQK8_0];  // 32 signed 8-bit quants
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

struct BlockQ2_K {
    u8 scales[kQK_K / 16]; // 16 bytes: 4-bit scale (lo) and 4-bit min (hi) per 16 elems
    u8 qs[kQK_K / 4];      // 64 bytes: 2-bit quants (4 elems per byte)
    u16 d;                 // fp16 super-block scale
    u16 dmin;              // fp16 super-block min
};
static_assert(sizeof(BlockQ2_K) == 84, "BlockQ2_K must be 84 bytes");

struct BlockQ3_K {
    u8 hmask[kQK_K / 8];   // 32 bytes: high 1 bit of each 3-bit quant
    u8 qs[kQK_K / 4];      // 64 bytes: low 2 bits of each 3-bit quant
    u8 scales[12];         // 12 bytes: packed 6-bit unsigned scales (subtract 32 to use)
    u16 d;                 // fp16 super-block scale
};
static_assert(sizeof(BlockQ3_K) == 110, "BlockQ3_K must be 110 bytes");

inline void unpack_q3_k_scales(const u8 scales[12], i8 out_sc[16]) noexcept {
    constexpr u32 kMask1 = 0x03030303u;
    constexpr u32 kMask2 = 0x0f0f0f0fu;
    u32 aux[4]{};
    std::memcpy(aux, scales, 12);
    const u32 tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kMask2) | (((tmp >> 4) & kMask1) << 4);
    aux[3] = ((aux[1] >> 4) & kMask2) | (((tmp >> 6) & kMask1) << 4);
    aux[0] = (aux[0] & kMask2) | (((tmp >> 0) & kMask1) << 4);
    aux[1] = (aux[1] & kMask2) | (((tmp >> 2) & kMask1) << 4);
    u8 raw[16]{};
    std::memcpy(raw, aux, 16);
    for (int i = 0; i < 16; ++i) {
        out_sc[i] = static_cast<i8>(static_cast<i32>(raw[i]) - 32);
    }
}

struct BlockQ4_K {
    u16 d;             // fp16 super-block scale
    u16 dmin;          // fp16 super-block min
    u8 scales[12];     // packed 6-bit scales and mins
    u8 qs[kQK_K / 2];  // 128 bytes = 256 4-bit quants
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

struct BlockQ6_K {
    u8 ql[kQK_K / 2];      // 128 bytes: lower 4 bits
    u8 qh[kQK_K / 4];      // 64 bytes: upper 2 bits
    i8 scales[kQK_K / 16]; // 16 bytes: 8-bit signed scales
    u16 d;                 // fp16 super-block scale
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

struct BlockIQ4_NL {
    u16 d;              // fp16 scale
    u8 qs[kQK4_NL / 2]; // 16 bytes = 32 4-bit indices
};
static_assert(sizeof(BlockIQ4_NL) == 18, "BlockIQ4_NL must be 18 bytes");

struct BlockQ5_0 {
    u16 d;       // fp16 scale
    u8 qh[4];    // 32 high bits (bit j -> element j)
    u8 qs[16];   // low 4 bits: elements j (lo nibble) and j+16 (hi nibble)
};
static_assert(sizeof(BlockQ5_0) == 22, "BlockQ5_0 must be 22 bytes");

struct BlockQ5_1 {
    u16 d;       // fp16 scale
    u16 m;       // fp16 min
    u8 qh[4];
    u8 qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24, "BlockQ5_1 must be 24 bytes");

struct BlockQ5_K {
    u16 d;              // fp16 super-block scale
    u16 dmin;           // fp16 super-block min
    u8 scales[12];      // packed 6-bit scales and mins (same packing as Q4_K)
    u8 qh[kQK_K / 8];   // 32 bytes: 5th bit of each quant
    u8 qs[kQK_K / 2];   // 128 bytes: low 4 bits
};
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K must be 176 bytes");

struct BlockIQ4_XS {
    u16 d;                 // fp16 super-block scale
    u16 scales_h;          // high 2 bits of the 8 sub-block 6-bit scales
    u8 scales_l[kQK_K / 64]; // 4 bytes: low 4 bits of the 8 sub-block scales
    u8 qs[kQK_K / 2];      // 128 bytes: 4-bit indices into the non-linear IQ4 table
};
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS must be 136 bytes");

inline constexpr std::array<i8, 16> kValuesIQ4NL = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline f32 fp16_to_fp32(u16 h) noexcept {
    const u32 sign = static_cast<u32>(h & 0x8000u) << 16;
    const u32 exp  = (h >> 10) & 0x1Fu;
    const u32 mant = h & 0x03FFu;

    u32 bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal fp16 -> normal fp32
            u32 m = mant;
            u32 e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    f32 out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline u16 fp32_to_fp16(f32 f) noexcept {
    u32 bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const u32 sign = (bits >> 16) & 0x8000u;
    const i32 exp  = static_cast<i32>((bits >> 23) & 0xFFu) - 127 + 15;
    u32 mant       = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<u16>(sign);
        }
        mant = (mant | 0x00800000u) >> static_cast<u32>(1 - exp);
        return static_cast<u16>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            return static_cast<u16>(sign | 0x7E00u);  // NaN
        }
        return static_cast<u16>(sign | 0x7C00u);  // Inf
    }
    const u32 rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        return static_cast<u16>(sign | (static_cast<u32>(exp + 1) << 10));
    }
    return static_cast<u16>(sign | (static_cast<u32>(exp) << 10) | (rounded >> 13));
}

inline f32 bf16_to_fp32(u16 b) noexcept {
    const u32 bits = static_cast<u32>(b) << 16;
    f32 out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline u64 ggml_row_bytes(u32 ggml_type_id, u64 cols) noexcept {
    switch (ggml_type_id) {
        case kGGMLTypeF32:    return cols * sizeof(f32);
        case kGGMLTypeF16:    return cols * sizeof(u16);
        case kGGMLTypeBF16:   return cols * sizeof(u16);
        case kGGMLTypeQ4_0:   return (cols / kQK4_0) * sizeof(BlockQ4_0);
        case kGGMLTypeQ8_0:   return (cols / kQK8_0) * sizeof(BlockQ8_0);
        case kGGMLTypeQ2_K:   return (cols / kQK_K) * sizeof(BlockQ2_K);
        case kGGMLTypeQ3_K:   return (cols / kQK_K) * sizeof(BlockQ3_K);
        case kGGMLTypeQ4_K:   return (cols / kQK_K) * sizeof(BlockQ4_K);
        case kGGMLTypeQ6_K:   return (cols / kQK_K) * sizeof(BlockQ6_K);
        case kGGMLTypeIQ4_NL: return (cols / kQK4_NL) * sizeof(BlockIQ4_NL);
        case kGGMLTypeQ5_0:   return (cols / 32) * sizeof(BlockQ5_0);
        case kGGMLTypeQ5_1:   return (cols / 32) * sizeof(BlockQ5_1);
        case kGGMLTypeQ5_K:   return (cols / kQK_K) * sizeof(BlockQ5_K);
        case kGGMLTypeIQ4_XS: return (cols / kQK_K) * sizeof(BlockIQ4_XS);
        default:              return 0;
    }
}

}  // namespace wininfer::cpu
