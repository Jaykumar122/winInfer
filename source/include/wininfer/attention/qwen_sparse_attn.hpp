#pragma once
// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/cpu/thread_pool.hpp"

#include <utility>
#include <vector>

namespace wininfer::kv {
class KvHierarchy;
}

namespace wininfer::cuda {
class CudaBackend;
}

namespace wininfer::attention {

enum class IndexerBackend : u8 {
    Reference = 0,
    Avx2 = 1,
    Cuda = 2,
    Auto = 3
};

struct IndexerConfig {
    IndexerBackend backend = IndexerBackend::Auto;
    u32 tile_size = 64;
    u32 batch_size = 32;
    u64 gpu_budget_mb = 64;
    u32 threads = 0;
    bool stats_enabled = false;
};

struct IndexerStats {
    f64 score_ms = 0.0;
    f64 topk_ms = 0.0;
    f64 gqa_ms = 0.0;
    u64 total_scored_pairs = 0;
    u64 avx2_calls = 0;
    u64 cuda_calls = 0;
};

struct KvCacheLayer {
    u32 max_seq = 0;
    u32 num_kv_heads = 2;
    u32 head_dim = 256;
    u32 indexer_kv_heads = 0;
    u32 indexer_head_dim = 0;
    u32 seq_len = 0;

    // Optional hierarchical KV cache (when non-null, k_cache/v_cache are not allocated)
    kv::KvHierarchy* hierarchy = nullptr;
    u32 kv_layer_index = 0;

    // [max_seq, num_kv_heads, head_dim]
    std::vector<f32> k_cache;
    std::vector<f32> v_cache;

    // Optional [max_seq, indexer_kv_heads, indexer_head_dim]
    std::vector<f32> indexer_k_cache;

    // Preallocated scratch buffers (zero heap allocations during decode)
    std::vector<u32> selected_positions_scratch;
    std::vector<std::pair<f32, u32>> scored_scratch;
    std::vector<f32> logits_scratch;
    std::vector<f32> probs_scratch;
    std::vector<f32> q_proj_scratch;
    std::vector<f32> k_proj_scratch;
    std::vector<f32> v_proj_scratch;
    std::vector<f32> attn_out_scratch;
    std::vector<f32> gate_proj_scratch;
    std::vector<f32> idx_q_scratch;
    std::vector<f32> idx_k_scratch;
    std::vector<u32> block_prefetch_scratch;
    std::vector<f32> k_gather_scratch;
    std::vector<f32> v_gather_scratch;
    std::vector<f32> idx_q_sum_scratch;
    std::vector<f32> idx_scores_scratch;
    IndexerStats indexer_stats{};

    Status init(
        u32 in_max_seq,
        u32 in_num_kv_heads = 2,
        u32 in_head_dim = 256,
        u32 in_indexer_kv_heads = 0,
        u32 in_indexer_head_dim = 0,
        kv::KvHierarchy* in_hierarchy = nullptr,
        u32 in_kv_layer_index = 0);

    void reset() noexcept {
        seq_len = 0;
        indexer_stats = {};
    }
    void truncate(u32 new_seq_len) noexcept {
        if (seq_len > new_seq_len) {
            seq_len = new_seq_len;
        }
    }

    bool has_indexer() const noexcept {
        return indexer_kv_heads > 0 && indexer_head_dim > 0 && !indexer_k_cache.empty();
    }

    f32* k_at(u32 pos) noexcept {
        return k_cache.data() + static_cast<u64>(pos) * num_kv_heads * head_dim;
    }
    const f32* k_at(u32 pos) const noexcept {
        return k_cache.data() + static_cast<u64>(pos) * num_kv_heads * head_dim;
    }

    f32* v_at(u32 pos) noexcept {
        return v_cache.data() + static_cast<u64>(pos) * num_kv_heads * head_dim;
    }
    const f32* v_at(u32 pos) const noexcept {
        return v_cache.data() + static_cast<u64>(pos) * num_kv_heads * head_dim;
    }

    f32* indexer_k_at(u32 pos) noexcept {
        return indexer_k_cache.data() + static_cast<u64>(pos) * indexer_kv_heads * indexer_head_dim;
    }
    const f32* indexer_k_at(u32 pos) const noexcept {
        return indexer_k_cache.data() + static_cast<u64>(pos) * indexer_kv_heads * indexer_head_dim;
    }

    Status append(const f32* k, const f32* v, const f32* idx_k = nullptr);
    Status append_batch(const f32* k, const f32* v, const f32* idx_k, u32 count);
};

struct QwenSparseAttnParams {
    u32 num_heads = 16;
    u32 num_kv_heads = 2;
    u32 head_dim = 256;
    u32 rot_dim = 64;
    f32 rope_theta = 10000000.0f;
    bool rope_interleaved = true;
    f32 rms_norm_eps = 1e-6f;

    // Sparse indexer parameters
    u32 indexer_n_heads = 4;
    u32 indexer_kv_heads = 1;
    u32 indexer_head_dim = 128;
    u32 indexer_budget = 2048;

    // Optional QK-norm weights [head_dim] (if nullptr, unit weight RMSNorm is applied;
    // set apply_qk_norm = false to skip QK-norm).
    bool apply_qk_norm = true;
    const f32* q_norm_weight = nullptr;
    const f32* k_norm_weight = nullptr;
};

struct QwenSparseAttnWeights {
    u32 hidden_size = 2048;
    QwenSparseAttnParams params;

    // Projection matrices: [out_dim, hidden_size]
    const u8* wq = nullptr;
    u32 wq_type = 0;
    const u8* wk = nullptr;
    u32 wk_type = 0;
    const u8* wv = nullptr;
    u32 wv_type = 0;
    const u8* wo = nullptr;
    u32 wo_type = 0;

    // Optional sigmoid output gate: [num_heads * head_dim, hidden_size]
    const u8* w_gate = nullptr;
    u32 w_gate_type = 0;

    // Optional indexer projections
    const u8* w_idx_q = nullptr;
    u32 w_idx_q_type = 0;
    const u8* w_idx_k = nullptr;
    u32 w_idx_k_type = 0;
};

// Core attention step operating on pre-projected Q, K, V (in-place modified for QK-norm & RoPE):
// - q: [num_heads, head_dim]
// - k: [num_kv_heads, head_dim]
// - v: [num_kv_heads, head_dim]
// - out_gate: optional [num_heads * head_dim] (sigmoid gate applied before output)
// - idx_q: optional [indexer_n_heads, indexer_head_dim]
// - idx_k: optional [indexer_kv_heads, indexer_head_dim]
// - out: [num_heads * head_dim]
Status qwen_sparse_attention_step(
    KvCacheLayer& cache,
    const QwenSparseAttnParams& params,
    u32 pos,
    f32* q,
    f32* k,
    const f32* v,
    const f32* out_gate,
    const f32* idx_q,
    const f32* idx_k,
    f32* out);

// Batched attention prefill operating on [batch_m, ...] buffers:
// - q_and_gate_batch: [batch_m, num_heads, 2, head_dim] (stride 2 * num_heads * head_dim; Q modified in-place)
// - k_batch: [batch_m, num_kv_heads, head_dim] (modified in-place for QK-norm & RoPE)
// - v_batch: [batch_m, num_kv_heads, head_dim]
// - idx_q_batch: optional [batch_m, indexer_n_heads, indexer_head_dim]
// - idx_k_batch: optional [batch_m, indexer_kv_heads, indexer_head_dim]
// - out_batch: [batch_m, num_heads * head_dim]
Status qwen_sparse_attention_batch(
    cpu::ThreadPool& pool,
    KvCacheLayer& cache,
    const QwenSparseAttnParams& params,
    u32 start_pos,
    u32 batch_m,
    f32* q_and_gate_batch,
    f32* k_batch,
    const f32* v_batch,
    const f32* idx_q_batch,
    const f32* idx_k_batch,
    f32* out_batch,
    const IndexerConfig* indexer_cfg = nullptr,
    cuda::CudaBackend* cuda_backend = nullptr);

// Full layer wrapper including quantized Q/K/V/gate/indexer/output projections.
Status qwen_sparse_attention_layer(
    cpu::ThreadPool& pool,
    KvCacheLayer& cache,
    const QwenSparseAttnWeights& weights,
    u32 pos,
    const f32* hidden_in,
    f32* hidden_out);

}  // namespace wininfer::attention
