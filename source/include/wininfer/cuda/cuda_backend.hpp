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
#include <vector>

namespace wininfer::cuda {

inline constexpr u32 kGgmlTypeF32  = 0;
inline constexpr u32 kGgmlTypeF16  = 1;
inline constexpr u32 kGgmlTypeQ4_0 = 2;
inline constexpr u32 kGgmlTypeQ8_0 = 8;
inline constexpr u32 kGgmlTypeQ4_K = 12;
inline constexpr u32 kGgmlTypeBF16 = 30;

inline constexpr u32 kQ4_0BlockSize = 32;
inline constexpr u32 kQ8_0BlockSize = 32;
inline constexpr u32 kQ4_KBlockSize = 256;

#pragma pack(push, 1)
struct BlockQ4_0 {
    u16 d;                     // fp16 scale
    u8 qs[kQ4_0BlockSize / 2]; // 32 4-bit quants (0..15 low nibbles, 16..31 high nibbles)
};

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

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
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

inline f32 bf16_to_fp32(u16 b) noexcept {
    const u32 bits = static_cast<u32>(b) << 16;
    f32 out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline u16 fp32_to_bf16(f32 f) noexcept {
    u32 bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<u16>((bits >> 16) | 0x0040u);
    }
    const u32 lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<u16>(bits >> 16);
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
    static constexpr u64 kWddmSafetyReserveBytes = 256ULL * 1024ULL * 1024ULL;
    static constexpr u32 kScratchMaxXFloats = 256u * 8192u;   // 8 MiB (covers M=256 prefill @ K=8192)
    static constexpr u32 kScratchMaxYFloats = 256u * 12288u;  // 12 MiB (covers M=256 prefill @ N=12288)
    static constexpr u32 kMaxBatchGemmM = 256u;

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
    u64 query_free_vram_bytes() const noexcept;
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
    Status vec_dot_f16(const u16* d_weight_f16, const f32* d_x, f32* d_y, u32 rows, u32 cols);
    Status vec_dot_bf16(const u16* d_weight_bf16, const f32* d_x, f32* d_y, u32 rows, u32 cols);
    Status vec_dot_q4_0(const BlockQ4_0* d_weight_q4_0,
                        const f32* d_x,
                        f32* d_y,
                        u32 rows,
                        u32 cols);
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

    // Persistent resident-weight GEMV: uses preallocated pinned + VRAM scratch buffers.
    // Supports ggml_type_id: F32(0), F16(1), Q8_0(8), Q4_K(12), BF16(30).
    Status gemv_resident_async(const VramAllocation& weight_vram,
                               u32 ggml_type_id,
                               const f32* host_x,
                               u32 rows,
                               u32 cols);
    Status gemv_resident_finish(f32* host_y, u32 rows);
    Status gemv_resident_sync(const VramAllocation& weight_vram,
                              u32 ggml_type_id,
                              const f32* host_x,
                              f32* host_y,
                              u32 rows,
                              u32 cols);

    // Batched multi-token resident GEMM: X is [batch_m, cols], Y is [batch_m, rows] row-major.
    // Fast path for batch_m in [2, 8] on Q8_0, BF16, Q4_0 (loads weight rows once per warp).
    Status gemm_resident_batch_sync(const VramAllocation& weight_vram,
                                    u32 ggml_type_id,
                                    const f32* host_X_flat,
                                    f32* host_Y_flat,
                                    u32 batch_m,
                                    u32 rows,
                                    u32 cols);

    // Fused resident Q/K/V batch GEMM: one H2D, three GEMMs, one D2H + single sync
    // (eliminates 2/3 of WDDM round-trips per full-attention layer).
    Status gemm_qkv_resident_batch_async(const VramAllocation& q_vram, u32 q_type, u32 q_rows,
                                         const VramAllocation& k_vram, u32 k_type, u32 k_rows,
                                         const VramAllocation& v_vram, u32 v_type, u32 v_rows,
                                         const f32* host_X_flat,
                                         u32 batch_m,
                                         u32 cols);
    Status gemm_qkv_resident_batch_finish(f32* host_q_out, u32 q_rows,
                                          f32* host_k_out, u32 k_rows,
                                          f32* host_v_out, u32 v_rows,
                                          u32 batch_m);
    Status gemm_qkv_resident_batch_sync(const VramAllocation& q_vram, u32 q_type, u32 q_rows,
                                        const VramAllocation& k_vram, u32 k_type, u32 k_rows,
                                        const VramAllocation& v_vram, u32 v_type, u32 v_rows,
                                        const f32* host_X_flat,
                                        f32* host_q_out,
                                        f32* host_k_out,
                                        f32* host_v_out,
                                        u32 batch_m,
                                        u32 cols);

    // Fused Hyper-Connection mix: [down -> silu_scale(+inject) -> up -> gated_sum] in one GPU sync.
    // Input: host_xn [hc * hs]. Output: host_layer_in [hs], optional host_inject [hc].
    Status hc_mix_fused_sync(const VramAllocation& down_vram,
                             u32 down_type_id,
                             const VramAllocation& up_vram,
                             u32 up_type_id,
                             bool has_inject,
                             const f32* host_xn,
                             f32* host_layer_in,
                             f32* host_inject,
                             u32 hc,
                             u32 hs,
                             u32 lr);

    // Fused MTP eh_proj (W_e*e + W_h*h) in one H2D, two GEMMs, broadcast-add, one D2H + sync.
    Status gemm_eh_pair_sync(const VramAllocation& we_vram,
                             const VramAllocation& wh_vram,
                             u32 q_type,
                             const f32* host_e_norm,
                             const f32* host_h_norm_batch,
                             f32* host_out_batch,
                             u32 batch_m,
                             u32 hc,
                             u32 hs);

    // Batched fused Hyper-Connection mix (Campaign E2): one H2D, per-token fused kernels on
    // stream, one D2H + single synchronize. When norm_vram is provided, host_xn_batch is raw
    // unnormalized streams_batch and RMSNorm runs on GPU inside the same launch/graph.
    Status hc_mix_fused_batch_sync(const VramAllocation& down_vram,
                                   u32 down_type_id,
                                   const VramAllocation& up_vram,
                                   u32 up_type_id,
                                   bool has_inject,
                                   const f32* host_xn_batch,
                                   f32* host_layer_in_batch,
                                   f32* host_inject_batch,
                                   u32 batch_m,
                                   u32 hc,
                                   u32 hs,
                                   u32 lr,
                                   const VramAllocation* norm_vram = nullptr,
                                   f32 rms_norm_eps = 1e-6f);

    // Asynchronous GPU shared-expert execution (gate+up -> SwiGLU -> down -> D2H)
    // Designed to overlap concurrently behind CPU routed-expert execution.
    Status shared_expert_async(const VramAllocation& gate_vram, u32 gate_type,
                               const VramAllocation& up_vram, u32 up_type,
                               const VramAllocation& down_vram, u32 down_type,
                               const f32* host_input, u32 hs, u32 sh_inter);
    Status shared_expert_finish(f32* host_out, u32 hs);
    Status shared_expert_batch_async(const VramAllocation& gate_vram, u32 gate_type,
                                     const VramAllocation& up_vram, u32 up_type,
                                     const VramAllocation& down_vram, u32 down_type,
                                     const f32* host_input_batch, u32 batch_m, u32 hs, u32 sh_inter);
    Status shared_expert_batch_finish(f32* host_out_batch, u32 batch_m, u32 hs);
    // Records an event on the backend stream right after shared_expert_batch_async so a
    // secondary offload compute stream can overlap DMA while waiting on shared expert SMs.
    void* record_shared_event() noexcept;

    // Sparse-indexer F32 GEMM: S_out[m, t] = dot(Q_sum[m], K_idx[t])
    // Q_sum is [batch_m, head_dim], K_idx is [seq_len, head_dim], S_out is [batch_m, seq_len].
    // Bounded by gpu_budget_mb; tiles seq_len if needed or returns BoundsError so CPU fallback works.
    Status indexer_score_sync(const f32* host_q_sum,
                              const f32* host_k_idx,
                              f32* host_s_out,
                              u32 batch_m,
                              u32 seq_len,
                              u32 head_dim,
                              u64 gpu_budget_mb);

    u64 pcie_h2d_bytes() const noexcept { return pcie_h2d_bytes_.load(std::memory_order_relaxed); }
    u64 pcie_d2h_bytes() const noexcept { return pcie_d2h_bytes_.load(std::memory_order_relaxed); }
    void reset_pcie_counters() noexcept {
        pcie_h2d_bytes_.store(0, std::memory_order_relaxed);
        pcie_d2h_bytes_.store(0, std::memory_order_relaxed);
    }

private:
    Status dispatch_resident_kernel(const VramAllocation& weight_vram,
                                    u32 ggml_type_id,
                                    u32 rows,
                                    u32 cols);

    bool available_ = false;
    CudaDeviceInfo device_info_{};
    void* stream_ = nullptr;
    void* sync_event_ = nullptr;
    void* shared_event_ = nullptr;
    VramAllocation d_x_scratch_{};
    VramAllocation d_y_scratch_{};
    VramAllocation d_hc_xn_scratch_{};
    VramAllocation d_idx_q_{};
    VramAllocation d_idx_k_{};
    VramAllocation d_idx_s_{};
    PinnedAllocation h_pinned_x_{};
    PinnedAllocation h_pinned_y_{};
    struct SharedGraphEntry {
        const void* gate = nullptr;
        const void* up = nullptr;
        const void* down = nullptr;
        u32 hs = 0;
        u32 sh_inter = 0;
        u32 batch_m = 0;
        void* exec = nullptr;
    };
    std::vector<SharedGraphEntry> shared_batch_graphs_;
    struct HcGraphEntry {
        const void* down = nullptr;
        const void* up = nullptr;
        const void* norm = nullptr;
        u32 down_type = 0;
        u32 up_type = 0;
        u32 hs = 0;
        u32 hc = 0;
        u32 lr = 0;
        u32 batch_m = 0;
        bool has_inject = false;
        void* exec = nullptr;
    };
    std::vector<HcGraphEntry> hc_batch_graphs_;
    std::atomic<u64> vram_allocated_bytes_{0};
    std::atomic<u64> pcie_h2d_bytes_{0};
    std::atomic<u64> pcie_d2h_bytes_{0};
    mutable std::mutex mutex_;
};

}  // namespace wininfer::cuda
