#pragma once

#include "wininfer/core/types.hpp"

#include <cstdint>
#include <vector>

namespace wininfer::cuda {

// Campaign 064: GPU-resident DeltaNet block (K1 qkv_gate + K3 conv_silu + K4 qk_l2norm
// + K5 gated delta-rule recurrence + K6 gated RMSNorm (sigmoid) + K7 ssm_out)
// executing in ONE single PCIe round trip per layer with zero-copy 4-slot speculative rollback.
class GpuDeltaNet {
public:
    static constexpr u32 kPoolSlots = 4u;
    static constexpr u32 kMaxBatchM = 4u;

    GpuDeltaNet() = default;
    ~GpuDeltaNet();

    GpuDeltaNet(const GpuDeltaNet&) = delete;
    GpuDeltaNet& operator=(const GpuDeltaNet&) = delete;

    bool init(u32 num_dn_layers,
              u32 hidden_size,
              u32 num_key_heads,
              u32 num_value_heads,
              u32 key_head_dim,
              u32 value_head_dim,
              u32 conv_kernel_dim,
              f32 rms_norm_eps);

    void shutdown();

    bool upload_layer(u32 dn_idx,
                      const void* qkv_gate_q80,
                      u64 qkv_gate_bytes,
                      const void* ssm_out_q80,
                      u64 ssm_out_bytes,
                      const f32* conv_weight_f32,
                      const f32* a_coeff_f32,
                      const f32* dt_bias_f32,
                      const f32* norm_weight_f32);

    bool upload_state(u32 dn_idx,
                      const f32* cpu_S,
                      const f32* cpu_conv_buf,
                      u32 cpu_conv_pos);

    bool download_state(u32 dn_idx,
                        f32* cpu_S,
                        f32* cpu_conv_buf,
                        u32& cpu_conv_pos) const;

    // Executes K1+K2+K3+K4+K5+K6+K7 on GPU in ONE round trip (host_x [M, hidden], host_ba [M, 2*Hv] -> host_y [M, hidden]).
    // Writes speculative versions t=0..M-1 into pool slots (cur + 1 + t) % kPoolSlots.
    bool forward_batch(u32 dn_idx,
                       u32 batch_m,
                       const f32* host_x_norm,
                       const f32* host_beta_alpha,
                       f32* host_y_out);

    // Zero-copy speculative commit: advances cur_slot = (cur_slot + 1 + accepted_drafts) % kPoolSlots for all layers.
    void commit(u32 accepted_drafts);

    bool is_ready() const noexcept { return initialized_ && all_uploaded_; }
    void mark_ready() noexcept { all_uploaded_ = true; }
    u32 num_layers() const noexcept { return num_layers_; }
    u64 allocated_bytes() const noexcept { return allocated_bytes_; }

private:
    struct LayerBufs {
        void* d_qkv_gate = nullptr;
        void* d_ssm_out = nullptr;
        f32* d_conv_w = nullptr;
        f32* d_a_coeff = nullptr;
        f32* d_dt_bias = nullptr;
        f32* d_norm_w = nullptr;
        f32* d_S_pool[kPoolSlots]{};     // Each: Hv * DK * DV floats (2.00 MiB)
        f32* d_conv_pool[kPoolSlots]{};  // Each: 3 * conv_dim floats (96 KiB)
        void* graphs[kMaxBatchM][kPoolSlots]{}; // cudaGraphExec_t per (M-1, cur_slot)
        u32 cur_slot = 0u;
    };

    bool initialized_ = false;
    bool all_uploaded_ = false;
    u32 num_layers_ = 0u;
    u32 hs_ = 0u;
    u32 hk_ = 0u;
    u32 hv_ = 0u;
    u32 dk_ = 0u;
    u32 dv_ = 0u;
    u32 conv_k_ = 0u;
    u32 key_dim_ = 0u;
    u32 val_dim_ = 0u;
    u32 conv_dim_ = 0u;
    f32 eps_ = 1e-6f;
    u64 allocated_bytes_ = 0u;

    std::vector<LayerBufs> layers_;

    // Shared device scratch & pinned host staging (orchestrator thread only)
    void* stream_ = nullptr;
    void* ev_done_ = nullptr;
    f32* d_x_ = nullptr;
    f32* d_ba_ = nullptr;
    f32* d_qkv_gate_out_ = nullptr; // [M, conv_dim + val_dim]
    f32* d_conv_out_ = nullptr;     // [M, conv_dim]
    f32* d_o_ = nullptr;            // [M, val_dim]
    f32* d_ssm_in_ = nullptr;       // [M, val_dim]
    f32* d_y_ = nullptr;            // [M, hs]
    f32* h_x_pinned_ = nullptr;
    f32* h_ba_pinned_ = nullptr;
    f32* h_y_pinned_ = nullptr;
};

} // namespace wininfer::cuda
