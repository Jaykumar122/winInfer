#pragma once
// WinInfer KV Cache Compression and Quantization
// Owner: Agent C (WinInfer Campaign 008)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"

#include <vector>

namespace wininfer::kv {

enum class KvCompressionMode : int {
    NoneF32 = 0,
    Fp16 = 1,
    Int8 = 2
};

struct KvQuantErrorStats {
    f32 max_abs_err = 0.0f;
    f32 rms_err = 0.0f;
    f32 cosine_sim = 1.0f;
};

// Returns the exact compressed byte size for a [token_count, num_kv_heads, head_dim]
// KV tensor slice under compression_mode (0=NoneF32, 1=Fp16, 2=Int8).
// Returns 0 if compression_mode is invalid, any dimension is 0, or size overflows u32.
u32 kv_compressed_bytes(u32 token_count, u32 num_kv_heads, u32 head_dim, int compression_mode);

// Encodes a [token_count, num_kv_heads, head_dim] f32 KV tensor slice into dst.
Status encode_kv_tensor(const f32* src,
                        u32 token_count,
                        u32 num_kv_heads,
                        u32 head_dim,
                        int compression_mode,
                        std::vector<u8>& dst);

// Decodes a compressed KV tensor slice from src[0..src_bytes) into dst [token_count, num_kv_heads, head_dim].
Status decode_kv_tensor(const u8* src,
                        u32 src_bytes,
                        u32 token_count,
                        u32 num_kv_heads,
                        u32 head_dim,
                        int compression_mode,
                        f32* dst);

// Computes max absolute error, RMS error, and cosine similarity between ref and approx.
KvQuantErrorStats measure_kv_quant_error(const f32* ref, const f32* approx, u64 count);

// IEEE-754 binary16 scalar conversion helpers.
u16 f32_to_fp16(f32 val) noexcept;
f32 fp16_to_f32(u16 h) noexcept;

}  // namespace wininfer::kv
