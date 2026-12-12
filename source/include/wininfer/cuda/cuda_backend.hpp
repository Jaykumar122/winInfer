#pragma once
// Owner: Agent F (CUDA and Hybrid Scheduling)
// Optional CUDA Backend for GTX 1650 (SM 7.5, 4 GB WDDM)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"

#include <atomic>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>

namespace wininfer::cuda {

constexpr u32 kQ8_0BlockSize = 32;
constexpr u32 kQ4_KBlockSize = 256;

#pragma pack(push, 1)
struct BlockQ8_0 {
    u16 d;                     // fp16 scale
    i8 qs[kQ8_0BlockSize];     // 32 int8 quants
};

struct BlockQ4_K {
    u16 d;                     // fp16 super-block scale
    u16 dmin;                  // fp16 super-block min
    u8 scales[12];             // 6-bit packed scales and mins for 8 sub-blocks
    u8 qs[kQ4_KBlockSize / 2]; // 4-bit quants (256 nibbles = 128 bytes)
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

inline f32 fp16_to_fp32(u16 h) noexcept {
    const u32 sign = static_cast<u32>(h & 0x8000u) << 16;
    const u32 exp = (h >> 10) & 0x1Fu;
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
    const i32 exp = static_cast<i32>((bits >> 23) & 0xFFu) - 127 + 15;
    const u32 mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<u16>(sign);
        }
        const u32 m = mant | 0x00800000u;
        const u32 shift = static_cast<u32>(14 - exp);
        return static_cast<u16>(sign | (m >> shift));
    }
    if (exp >= 31) {
        if (mant == 0) {
            return static_cast<u16>(sign | 0x7C00u);
        }
        return static_cast<u16>(sign | 0x7E00u);
    }
    return static_cast<u16>(sign | (static_cast<u32>(exp) << 10) | (mant >> 13));
}

struct CudaDeviceInfo {
    int device_id = -1;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    u64 total_vram_bytes = 0;
    u64 free_vram_bytes = 0;
    u64 budget_vram_bytes = 0;
    int multi_processor_count = 0;
    u64 shared_mem_per_block = 0;
    int warp_size = 32;

    bool is_turing_or_newer() const noexcept {
        return compute_major > 7 || (compute_major == 7 && compute_minor >= 5);
    }
};

struct VramAllocation {
    void* ptr = nullptr;
    u64 bytes = 0;

    bool valid() const noexcept { return ptr != nullptr && bytes > 0; }
};

struct PinnedAllocation {
    void* ptr = nullptr;
    u64 bytes = 0;

    bool valid() const noexcept { return ptr != nullptr && bytes > 0; }
};

class CudaBackend {
public:
    // Cap at 2560 MiB on 4 GB WDDM GPUs (e.g. GTX 1650) so Windows DWM does not OOM.
    static constexpr u64 kDefaultWddmVramCapBytes = 2560ULL * 1024ULL * 1024ULL;

    CudaBackend() = default;
    ~CudaBackend();

    CudaBackend(const CudaBackend&) = delete;
    CudaBackend& operator=(const CudaBackend&) = delete;

    Status initialize(int device_id = 0,
                      u64 vram_budget_cap_bytes = kDefaultWddmVramCapBytes);
    void shutdown();

    bool is_available() const noexcept { return available_; }
    const CudaDeviceInfo& device_info() const noexcept { return device_info_; }

    Status refresh_vram_info();

    u64 vram_budget_bytes() const noexcept { return device_info_.budget_vram_bytes; }
    u64 vram_allocated_bytes() const noexcept {
        return vram_allocated_bytes_.load(std::memory_order_acquire);
    }
    u64 vram_remaining_budget_bytes() const noexcept;
    bool can_allocate_vram(u64 bytes) const noexcept;

    Result<VramAllocation> allocate_vram(u64 bytes);
    Status free_vram(VramAllocation& alloc);

    Result<PinnedAllocation> allocate_pinned(u64 bytes);
    Status free_pinned(PinnedAllocation& alloc);

    Status copy_h2d_async(void* dst_device, const void* src_host, u64 bytes);
    Status copy_d2h_async(void* dst_host, const void* src_device, u64 bytes);
    Status copy_h2d_sync(void* dst_device, const void* src_host, u64 bytes);
    Status copy_d2h_sync(void* dst_host, const void* src_device, u64 bytes);
    Status synchronize();

    Status gemv_f32(const f32* d_weight_rm, const f32* d_x, f32* d_y, u32 rows, u32 cols);
    Status vec_dot_q8_0(const BlockQ8_0* d_weight_q8,
                        const f32* d_x,
                        f32* d_y,
                        u32 rows,
                        u32 cols);
    Status vec_dot_q4_k(const BlockQ4_K* d_weight_q4k,
                        const f32* d_x,
                        f32* d_y,
                        u32 rows,
                        u32 cols);
    Status rmsnorm_f32(const f32* d_x,
                       const f32* d_weight,
                       f32* d_out,
                       u32 n,
                       f32 eps = 1e-5f);

private:
    bool available_ = false;
    CudaDeviceInfo device_info_{};
    void* stream_ = nullptr;
    std::atomic<u64> vram_allocated_bytes_{0};
    mutable std::mutex mutex_;
};

}  // namespace wininfer::cuda
