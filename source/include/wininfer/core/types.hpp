#pragma once
// WinInfer Core Types
// Owner: Agent A (Architecture and Integration)

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace wininfer {

using u8  = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8  = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

enum class DeviceType : u8 {
    CPU = 0,
    CUDA = 1,
    Hybrid = 2
};

inline bool checked_mul_u64(u64 a, u64 b, u64& out) noexcept {
    if (a != 0 && b > (std::numeric_limits<u64>::max)() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_u64(u64 a, u64 b, u64& out) noexcept {
    if (b > (std::numeric_limits<u64>::max)() - a) {
        return false;
    }
    out = a + b;
    return true;
}

}  // namespace wininfer
