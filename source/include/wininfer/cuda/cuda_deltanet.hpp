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
    static constexpr u32 kMaxPrefillM = 256u;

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

    // Optional single-slab weight arena (256B aligned) to eliminate WDDM 2 MiB-slab fragmentation
    // across 240+ individual cudaMalloc calls (~60-100 MiB saved on 4 GB GTX 1650).
    bool init_weight_arena(u64 total_bytes);

    bool upload_layer(u32 dn_idx,
                      const void* qkv_gate_q80,
                      u64 qkv_gate_bytes,
                      const void* ssm_out_q80,
                      u64 ssm_out_bytes,
                      const f32* conv_weight_f32,
                      const f32* a_coeff_f32,
                      const f32* dt_bias_f32,
                      const f32* norm_weight_f32,
                      const void* beta_alpha_bf16 = nullptr,
                      u64 beta_alpha_bytes = 0u);
    bool finish_uploads() const;

    // Access resident Q8_0 projection weights for batched prefill GEMM via CudaBackend.
    void* qkv_gate_ptr(u32 dn_idx) const noexcept {
        return dn_idx < layers_.size() ? layers_[dn_idx].d_qkv_gate : nullptr;
    }
    u64 qkv_gate_bytes(u32 dn_idx) const noexcept {
        return dn_idx < layers_.size() ? layers_[dn_idx].qkv_gate_bytes : 0u;
    }
    void* ssm_out_ptr(u32 dn_idx) const noexcept {
        return dn_idx < layers_.size() ? layers_[dn_idx].d_ssm_out : nullptr;
    }
    u64 ssm_out_bytes(u32 dn_idx) const noexcept {
        return dn_idx < layers_.size() ? layers_[dn_idx].ssm_out_bytes : 0u;
    }
    bool has_beta_alpha(u32 dn_idx) const noexcept {
        return dn_idx < layers_.size() && layers_[dn_idx].d_beta_alpha_bf16 != nullptr;
    }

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

    // Bind non-owning VRAM pointers for resident HC_attn down/up weights + upload hc_attn_norm
    // so decode (batch_m = 1..4) can fuse HC_attn RMSNorm+Mix directly into GpuDeltaNet's CUDA Graph.
    bool bind_hc_attn(u32 dn_idx,
                      const f32* host_hc_norm,
                      const void* d_hc_down,
                      u32 down_type_id,
                      const void* d_hc_up,
                      u32 up_type_id,
                      u32 hc,
                      u32 lr);
    // Bind non-owning VRAM pointers for resident HC_ffn weights+norm (zero extra VRAM)
    // so decode can fuse HC_attn + DeltaNet + hc_combine + HC_ffn in ONE graph & sync.
    bool bind_hc_ffn(u32 dn_idx,
                     const f32* d_hc_ffn_norm,
                     const void* d_hc_ffn_down,
                     u32 down_type_id,
                     const void* d_hc_ffn_up,
                     u32 up_type_id);
    bool has_hc_attn(u32 dn_idx) const noexcept {
        return dn_idx < layers_.size() && layers_[dn_idx].d_hc_norm != nullptr &&
               layers_[dn_idx].d_hc_down != nullptr && layers_[dn_idx].d_hc_up != nullptr;
    }
    bool has_hc_ffn(u32 dn_idx) const noexcept {
        return has_hc_attn(dn_idx) && layers_[dn_idx].d_hc_ffn_norm != nullptr &&
               layers_[dn_idx].d_hc_ffn_down != nullptr && layers_[dn_idx].d_hc_ffn_up != nullptr;
    }

    // Fused HC_attn (RMSNorm + down + SiLU/inject + up + gated_sum) + DeltaNet (K1..K7)
    // in ONE H2D, ONE CUDA graph launch, ONE event sync, and ONE D2H (eliminates 30 round-trips/batch).
    bool forward_hc_attn_batch(u32 dn_idx,
                               u32 batch_m,
                               const f32* host_streams_batch,
                               f32* host_inject_out,
                               f32* host_attn_out);

    // Fused HC_attn + DeltaNet + hc_combine(attn_out) + HC_ffn_mix in ONE H2D, ONE graph, ONE sync.
    // Eliminates 30 separate hc_mix_fused_batch_sync round-trips & 30 CPU combine passes per batch.
    bool forward_hc_attn_ffn_batch(u32 dn_idx,
                                   u32 batch_m,
                                   const f32* host_streams_in,
                                   f32* host_streams_out,
                                   f32* host_ffn_inject_out,
                                   f32* host_ffn_layer_in_out);

    // Executes an entire prefill chunk (1 <= batch_m <= kMaxPrefillM) in-place on cur_slot
    // in ONE H2D + ONE D2H round trip, keeping conv/recurrence/norm/SSM_out on GPU.
    bool forward_prefill_chunk(u32 dn_idx,
                               u32 batch_m,
                               const f32* host_x_norm,
                               const f32* host_beta_alpha,
                               f32* host_y_out);

    // Fused HC_attn + DeltaNet prefill chunk (0 extra VRAM: reuses d_pf_qkv_gate_/d_pf_conv_out_/d_pf_o_).
    // Eliminates the intermediate WDDM sync and 2 MiB D2H+H2D layer_in bounce per DeltaNet layer-chunk.
    bool forward_hc_attn_prefill_chunk(u32 dn_idx,
                                       u32 batch_m,
                                       const f32* host_streams_batch,
                                       f32* host_inject_out,
                                       f32* host_attn_out);

    // Fused HC_attn + DeltaNet + hc_combine + HC_ffn prefill chunk (1 <= batch_m <= kMaxPrefillM).
    // Keeps streams resident on GPU across DeltaNet (8 MiB lazy scratch), eliminating 30 H2D/D2H
    // round-trips and 30 CPU hc_combine passes per chunk. Returns false on scratch OOM so caller
    // can fall back to forward_hc_attn_prefill_chunk.
    bool forward_hc_attn_ffn_prefill_chunk(u32 dn_idx,
                                           u32 batch_m,
                                           const f32* host_streams_in,
                                           f32* host_streams_out,
                                           f32* host_ffn_inject_out,
                                           f32* host_ffn_layer_in_out);

    // Zero-copy speculative commit: advances cur_slot = (cur_slot + 1 + accepted_drafts) % kPoolSlots for all layers.
    void commit(u32 accepted_drafts);

    bool is_ready() const noexcept { return initialized_ && all_uploaded_; }
    void mark_ready() noexcept { all_uploaded_ = true; }
    u32 num_layers() const noexcept { return num_layers_; }
    u64 allocated_bytes() const noexcept { return allocated_bytes_; }

private:
    struct LayerBufs {
        void* d_qkv_gate = nullptr;
        u64 qkv_gate_bytes = 0u;
        void* d_ssm_out = nullptr;
        u64 ssm_out_bytes = 0u;
        u16* d_beta_alpha_bf16 = nullptr;
        f32* d_conv_w = nullptr;
        f32* d_a_coeff = nullptr;
        f32* d_dt_bias = nullptr;
        f32* d_norm_w = nullptr;
        f32* d_S_pool[kPoolSlots]{};     // Each: Hv * DK * DV floats (2.00 MiB)
        f32* d_conv_pool[kPoolSlots]{};  // Each: 3 * conv_dim floats (96 KiB)
        void* graphs[kMaxBatchM][kPoolSlots]{}; // cudaGraphExec_t per (M-1, cur_slot)
        void* fused_graphs[kMaxBatchM][kPoolSlots]{}; // fused HC_attn + DeltaNet graphs
        void* fused_ffn_graphs[kMaxBatchM][kPoolSlots]{}; // fused HC_attn + DeltaNet + combine + HC_ffn graphs
        f32* d_hc_norm = nullptr;               // owned: [hc * hs]
        const void* d_hc_down = nullptr;        // non-owning (owned by CudaBackend)
        u32 hc_down_type = 0u;
        const void* d_hc_up = nullptr;          // non-owning (owned by CudaBackend)
        u32 hc_up_type = 0u;
        const f32* d_hc_ffn_norm = nullptr;     // non-owning (owned by CudaBackend)
        const void* d_hc_ffn_down = nullptr;    // non-owning (owned by CudaBackend)
        u32 hc_ffn_down_type = 0u;
        const void* d_hc_ffn_up = nullptr;      // non-owning (owned by CudaBackend)
        u32 hc_ffn_up_type = 0u;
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
    void* alloc_weight_slice(u64 bytes);
    void* d_state_arena_ = nullptr;
    void* d_weights_arena_ = nullptr;
    u64 weight_arena_bytes_ = 0u;
    u64 weight_arena_off_ = 0u;
    void* d_pf_arena_ = nullptr;
    void* d_hc_arena_ = nullptr;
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

    // Lazy prefill-chunk scratch (allocated on first forward_prefill_chunk call, ~26 MiB VRAM)
    bool ensure_prefill_scratch();
    f32* d_pf_x_ = nullptr;         // [kMaxPrefillM, hs] (reused as output buffer for ssm_out)
    f32* d_pf_ba_ = nullptr;        // [kMaxPrefillM, 2*hv]
    f32* d_pf_qkv_gate_ = nullptr;  // [kMaxPrefillM, conv_dim + val_dim]
    f32* d_pf_conv_out_ = nullptr;  // [kMaxPrefillM, conv_dim]
    f32* d_pf_o_ = nullptr;         // [kMaxPrefillM, val_dim] (normed in-place for ssm_out input)
    f32* h_pf_x_pinned_ = nullptr;  // [kMaxPrefillM, hs]
    f32* h_pf_ba_pinned_ = nullptr; // [kMaxPrefillM, 2*hv]
    f32* h_pf_y_pinned_ = nullptr;  // [kMaxPrefillM, hs]
    f32* h_pf_streams_pinned_ = nullptr; // [kMaxPrefillM, hc * hs] (lazy host pinned)
    f32* h_pf_inj_pinned_ = nullptr;     // [kMaxPrefillM, hc] (lazy host pinned)
    u64 h_pf_streams_bytes_ = 0u;
    u64 h_pf_inj_bytes_ = 0u;

    // Lazy prefill HC_attn+DN+combine+HC_ffn streams scratch (~8 MiB VRAM)
    bool ensure_prefill_hc_ffn_scratch(u32 hc);
    void* d_pf_streams_arena_ = nullptr;
    f32* d_pf_streams_ = nullptr;   // [kMaxPrefillM, hc * hs]
    f32* d_pf_attn_inj_ = nullptr;  // [kMaxPrefillM, hc]
    u64 pf_streams_arena_bytes_ = 0u;

    // Lazy fused HC_attn + DeltaNet decode scratch (batch_m <= kMaxBatchM, ~400 KiB VRAM)
    bool ensure_hc_scratch(u32 hc, u32 lr);
    u32 hc_count_ = 0u;
    u32 hc_lr_ = 0u;
    f32* d_hc_streams_ = nullptr;
    f32* d_hc_xn_ = nullptr;
    f32* d_hc_down_out_ = nullptr;
    f32* d_hc_lo_ = nullptr;
    f32* d_hc_inj_ = nullptr;
    f32* d_hc_gate_ = nullptr;
    f32* h_hc_streams_pinned_ = nullptr;
    f32* h_hc_inj_pinned_ = nullptr;
};

} // namespace wininfer::cuda
