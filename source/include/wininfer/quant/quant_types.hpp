#pragma once
// Owner: Agent B (GGUF, Tensor and Quantization)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/gguf/gguf_types.hpp"

namespace wininfer {

struct QuantTypeTraits {
    u32 block_size = 0;   // Number of elements per block (qk)
    u32 type_size = 0;    // Byte size of one block
    bool is_quantized = false;
    bool decode_supported = false;
};

inline QuantTypeTraits get_quant_traits(GGMLType type) noexcept {
    switch (type) {
        case GGMLType::F32:     return {1,   4,   false, true};
        case GGMLType::F16:     return {1,   2,   false, true};
        case GGMLType::Q4_0:    return {32,  18,  true,  true};
        case GGMLType::Q4_1:    return {32,  20,  true,  true};
        case GGMLType::Q5_0:    return {32,  22,  true,  false};
        case GGMLType::Q5_1:    return {32,  24,  true,  false};
        case GGMLType::Q8_0:    return {32,  34,  true,  true};
        case GGMLType::Q8_1:    return {32,  36,  true,  false};
        case GGMLType::Q2_K:    return {256, 84,  true,  false};
        case GGMLType::Q3_K:    return {256, 110, true,  false};
        case GGMLType::Q4_K:    return {256, 144, true,  true};
        case GGMLType::Q5_K:    return {256, 176, true,  false};
        case GGMLType::Q6_K:    return {256, 210, true,  true};
        case GGMLType::Q8_K:    return {256, 292, true,  false};
        case GGMLType::IQ2_XXS: return {256, 66,  true,  false};
        case GGMLType::IQ2_XS:  return {256, 74,  true,  false};
        case GGMLType::IQ3_XXS: return {256, 98,  true,  false};
        case GGMLType::IQ1_S:   return {256, 50,  true,  false};
        case GGMLType::IQ4_NL:  return {32,  18,  true,  true};
        case GGMLType::IQ3_S:   return {256, 110, true,  false};
        case GGMLType::IQ2_S:   return {256, 82,  true,  false};
        case GGMLType::IQ4_XS:  return {256, 136, true,  false};
        case GGMLType::I8:      return {1,   1,   false, false};
        case GGMLType::I16:     return {1,   2,   false, false};
        case GGMLType::I32:     return {1,   4,   false, false};
        case GGMLType::I64:     return {1,   8,   false, false};
        case GGMLType::F64:     return {1,   8,   false, false};
        case GGMLType::IQ1_M:   return {256, 56,  true,  false};
        case GGMLType::BF16:    return {1,   2,   false, true};
        default:                return {0,   0,   false, false};
    }
}

inline u32 quant_block_size(GGMLType type) noexcept {
    return get_quant_traits(type).block_size;
}

inline u32 quant_type_size(GGMLType type) noexcept {
    return get_quant_traits(type).type_size;
}

inline Result<u64> tensor_nbytes(GGMLType type, u64 n_elements) {
    const QuantTypeTraits traits = get_quant_traits(type);
    if (traits.block_size == 0 || traits.type_size == 0) {
        return Status::error(
            StatusCode::UnsupportedFormat,
            "Unsupported GGMLType in tensor_nbytes: " + std::to_string(static_cast<u32>(type)));
    }
    if (n_elements % traits.block_size != 0) {
        return Status::error(
            StatusCode::InvalidArgument,
            "Element count is not divisible by quantization block size");
    }
    const u64 n_blocks = n_elements / traits.block_size;
    u64 total_bytes = 0;
    if (!checked_mul_u64(n_blocks, static_cast<u64>(traits.type_size), total_bytes)) {
        return Status::error(StatusCode::BoundsError, "Tensor byte size overflows uint64");
    }
    return total_bytes;
}

}  // namespace wininfer
