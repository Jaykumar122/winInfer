#pragma once
// Owner: Agent B (GGUF, Tensor and Quantization)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/gguf/gguf_types.hpp"

namespace wininfer {

// Scalar conversion helpers (IEEE 754 binary16 & bfloat16)
f32 f16_to_f32(u16 h) noexcept;
u16 f32_to_f16(f32 f) noexcept;
f32 bf16_to_f32(u16 b) noexcept;
u16 f32_to_bf16(f32 f) noexcept;

// Reference row dequantization to F32.
// Supports: F32, F16, BF16, Q4_0, Q4_1, Q8_0, Q4_K, Q6_K, IQ4_NL.
// Returns StatusCode::UnsupportedFormat for unimplemented types.
Status dequantize_row_to_f32(GGMLType type, const u8* src, f32* dst, u64 n_elements);

// Reference dot product between quantized weights and F32 activations, accumulated in F64.
// Returns StatusCode::UnsupportedFormat for unimplemented types.
Result<f32> vec_dot_ref_f32(GGMLType type, const u8* weights, const f32* x, u64 n_elements);

}  // namespace wininfer
