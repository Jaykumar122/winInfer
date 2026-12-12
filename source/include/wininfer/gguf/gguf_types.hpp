#pragma once
// Owner: Agent B (GGUF, Tensor and Quantization)

#include "wininfer/core/types.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace wininfer {

inline constexpr u32 GGUF_MAGIC = 0x46554747u;  // "GGUF" in little-endian
inline constexpr u32 GGUF_VERSION_2 = 2u;
inline constexpr u32 GGUF_VERSION_3 = 3u;
inline constexpr u32 GGUF_DEFAULT_ALIGNMENT = 32u;

enum class GgufValueType : u32 {
    Uint8   = 0,
    Int8    = 1,
    Uint16  = 2,
    Int16   = 3,
    Uint32  = 4,
    Int32   = 5,
    Float32 = 6,
    Bool    = 7,
    String  = 8,
    Array   = 9,
    Uint64  = 10,
    Int64   = 11,
    Float64 = 12
};

enum class GGMLType : u32 {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30
};

struct GgufValue;

struct GgufArray {
    GgufValueType elem_type = GgufValueType::Uint32;
    std::vector<GgufValue> elements;
};

struct GgufValue {
    using VariantType = std::variant<
        u8,
        i8,
        u16,
        i16,
        u32,
        i32,
        f32,
        bool,
        std::string,
        std::shared_ptr<GgufArray>,
        u64,
        i64,
        f64
    >;

    GgufValueType type = GgufValueType::Uint32;
    VariantType data = u32{0};

    std::optional<u64> as_uint() const noexcept {
        switch (type) {
            case GgufValueType::Uint8:  return std::get<u8>(data);
            case GgufValueType::Uint16: return std::get<u16>(data);
            case GgufValueType::Uint32: return std::get<u32>(data);
            case GgufValueType::Uint64: return std::get<u64>(data);
            default: return std::nullopt;
        }
    }

    std::optional<i64> as_int() const noexcept {
        switch (type) {
            case GgufValueType::Int8:   return std::get<i8>(data);
            case GgufValueType::Int16:  return std::get<i16>(data);
            case GgufValueType::Int32:  return std::get<i32>(data);
            case GgufValueType::Int64:  return std::get<i64>(data);
            default: return std::nullopt;
        }
    }

    std::optional<f64> as_float() const noexcept {
        if (type == GgufValueType::Float32) {
            return static_cast<f64>(std::get<f32>(data));
        }
        if (type == GgufValueType::Float64) {
            return std::get<f64>(data);
        }
        return std::nullopt;
    }

    std::optional<bool> as_bool() const noexcept {
        if (type == GgufValueType::Bool) {
            return std::get<bool>(data);
        }
        return std::nullopt;
    }

    const std::string* as_string() const noexcept {
        if (type == GgufValueType::String) {
            return &std::get<std::string>(data);
        }
        return nullptr;
    }

    const GgufArray* as_array() const noexcept {
        if (type == GgufValueType::Array) {
            return std::get<std::shared_ptr<GgufArray>>(data).get();
        }
        return nullptr;
    }
};

struct GgufTensorInfo {
    std::string name;
    u32 n_dims = 0;
    std::array<u64, 4> dims{1, 1, 1, 1};
    GGMLType type = GGMLType::F32;
    u64 relative_offset = 0;
    u64 absolute_offset = 0;
    u64 byte_size = 0;
    u32 shard_index = 0;

    bool n_elements(u64& out) const noexcept {
        if (n_dims == 0 || n_dims > 4) {
            return false;
        }
        u64 total = 1;
        for (u32 i = 0; i < n_dims; ++i) {
            if (!checked_mul_u64(total, dims[i], total)) {
                return false;
            }
        }
        out = total;
        return true;
    }
};

inline std::string_view ggml_type_name(GGMLType type) noexcept {
    switch (type) {
        case GGMLType::F32:     return "F32";
        case GGMLType::F16:     return "F16";
        case GGMLType::Q4_0:    return "Q4_0";
        case GGMLType::Q4_1:    return "Q4_1";
        case GGMLType::Q5_0:    return "Q5_0";
        case GGMLType::Q5_1:    return "Q5_1";
        case GGMLType::Q8_0:    return "Q8_0";
        case GGMLType::Q8_1:    return "Q8_1";
        case GGMLType::Q2_K:    return "Q2_K";
        case GGMLType::Q3_K:    return "Q3_K";
        case GGMLType::Q4_K:    return "Q4_K";
        case GGMLType::Q5_K:    return "Q5_K";
        case GGMLType::Q6_K:    return "Q6_K";
        case GGMLType::Q8_K:    return "Q8_K";
        case GGMLType::IQ2_XXS: return "IQ2_XXS";
        case GGMLType::IQ2_XS:  return "IQ2_XS";
        case GGMLType::IQ3_XXS: return "IQ3_XXS";
        case GGMLType::IQ1_S:   return "IQ1_S";
        case GGMLType::IQ4_NL:  return "IQ4_NL";
        case GGMLType::IQ3_S:   return "IQ3_S";
        case GGMLType::IQ2_S:   return "IQ2_S";
        case GGMLType::IQ4_XS:  return "IQ4_XS";
        case GGMLType::I8:      return "I8";
        case GGMLType::I16:     return "I16";
        case GGMLType::I32:     return "I32";
        case GGMLType::I64:     return "I64";
        case GGMLType::F64:     return "F64";
        case GGMLType::IQ1_M:   return "IQ1_M";
        case GGMLType::BF16:    return "BF16";
        default:                return "UNKNOWN";
    }
}

}  // namespace wininfer
