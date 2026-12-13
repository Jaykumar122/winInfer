#pragma once
// WinInfer Campaign 017: DFlash2 Draft Operators (Dynamic Grouped Causal Conv + Pairwise Selector)
// Isolated experimental module — does NOT alter default Qwen4 or MTP runtime paths.

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"

#include <vector>

namespace wininfer::dflash2 {

struct DFlash2Config {
    u32 num_layers = 5;
    u32 hidden_size = 2048;
    u32 intermediate_size = 6144;
    u32 num_q_heads = 16;
    u32 num_kv_heads = 2;
    u32 head_dim = 128;
    u32 sliding_window = 2048;
    u32 block_size = 8;
    u32 conv_kernel_size = 2;
    u32 conv_group_size = 16;
    u32 selector_rank = 256;
    u32 selector_top_k = 16;
    u32 vocab_size = 248320;
    u32 mask_token_id = 248077;
    u32 target_layers[5] = {19, 23, 27, 31, 35};  // 0-indexed WinInfer layers (1-idx: 20,24,28,32,36)
};

// Persistent 2-tap causal history state for one DFlash2 convolution site.
struct DynamicConvState {
    std::vector<f32> prev_x;  // [hidden_size], zero-initialized at sequence start / reset.
    void reset(u32 hidden_size) { prev_x.assign(hidden_size, 0.0f); }
};

// Scalar reference: 2-tap dynamic grouped causal depthwise convolution across `seq_len` tokens.
// x: [seq_len, hidden_size]
// conv_base: [hidden_size, 2, 2] laid out as (ch, tap, slot) — uses tap in {0=current, 1=prev}, slot 0=base weight
// dyn_delta: [seq_len, num_groups * 2] where num_groups = hidden_size / group_size (broadcast per group)
// out: [seq_len, hidden_size]
Status dynamic_grouped_conv2_scalar(
    const f32* x,
    const f32* conv_base,
    const f32* dyn_delta,
    DynamicConvState& state,
    f32* out,
    u32 seq_len,
    u32 hidden_size,
    u32 group_size);

// AVX2 accelerated 2-tap dynamic grouped causal depthwise convolution.
// Numerically matches dynamic_grouped_conv2_scalar within floating-point tolerance.
Status dynamic_grouped_conv2_avx2(
    const f32* x,
    const f32* conv_base,
    const f32* dyn_delta,
    DynamicConvState& state,
    f32* out,
    u32 seq_len,
    u32 hidden_size,
    u32 group_size);

// Exact deterministic top-k candidate selection from logits [vocab_size] (tie-break: lower token ID wins).
void select_top_k_exact(
    const f32* logits,
    u32 vocab_size,
    u32 top_k,
    u32* out_ids,
    f32* out_scores);

// Pairwise low-rank bilinear transition score between (prev_tok, next_tok) conditioned on gate[rank]:
// score = sum_r (pred_vec[r] * gate[r] * succ_vec[r])
f32 selector_pair_score_scalar(
    const f32* pred_vec,
    const f32* succ_vec,
    const f32* gate,
    u32 rank);

f32 selector_pair_score_avx2(
    const f32* pred_vec,
    const f32* succ_vec,
    const f32* gate,
    u32 rank);

// Bounded Viterbi / dynamic-programming path selector across `num_proposals` positions.
// anchor_id: verified anchor token (position 0).
// cand_ids: [num_proposals, top_k] candidate token IDs per proposal position.
// unary_scores: [num_proposals, top_k] unary log-prob / logit scores.
// pred_vecs / succ_vecs: [num_proposals, top_k, rank] pre-gathered low-rank vectors
//   (avoids materializing full [248320] intermediate score arrays).
// out_path: [num_proposals] selected draft token IDs.
Status selector_viterbi_dp(
    u32 num_proposals,
    u32 top_k,
    u32 rank,
    const u32* cand_ids,
    const f32* unary_scores,
    const f32* anchor_pred_vec,
    const f32* pred_vecs,
    const f32* succ_vecs,
    const f32* gates,
    f32 pair_weight,
    bool use_avx2,
    u32* out_path);

// ============================================================================
// Campaign 019: Exact reference-faithful operators matching
// sgl-project/sglang@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0
//   - python/sglang/kernels/ops/speculative/dflash_grouped_conv.py
//   - python/sglang/srt/models/dflash.py (CandidateSelector)
// Campaign 017 functions above are preserved unchanged for comparison.
// ============================================================================

// Side-0 block-local grouped dynamic convolution + side-1 delta extraction.
// coeffs: [seq_len, 2 * taps * num_groups] laid out [side(2), tap(taps), group(num_groups)]
// x: [seq_len, hidden_size]
// base_side0: [taps, hidden_size]
// out: [seq_len, hidden_size]
// out_d1: [seq_len, taps, num_groups]
Status conv_prepare_block_scalar(
    const f32* coeffs,
    const f32* x,
    const f32* base_side0,
    f32* out,
    f32* out_d1,
    u32 seq_len,
    u32 block_size,
    u32 hidden_size,
    u32 num_groups,
    u32 taps);

Status conv_prepare_block_avx2(
    const f32* coeffs,
    const f32* x,
    const f32* base_side0,
    f32* out,
    f32* out_d1,
    u32 seq_len,
    u32 block_size,
    u32 hidden_size,
    u32 num_groups,
    u32 taps);

// Side-1 block-local grouped dynamic convolution + residual add + RMSNorm.
Status conv_finish_add_rmsnorm_block(
    const f32* sublayer_out,
    const f32* d1,
    const f32* base_side1,
    const f32* residual,
    const f32* norm_weight,
    f32 eps,
    f32* out_norm,
    f32* out_residual,
    u32 seq_len,
    u32 block_size,
    u32 hidden_size,
    u32 num_groups,
    u32 taps);

// Exact SGLang@c19e9c7d CandidateSelector greedy forward walk (NOT Viterbi DP):
//   score[e, p, c] = unary[e, c] + dot(A[pred(e, p)] * hidden_proj[e], B[cand[e, c]])
//   idx_0 = argmax_c score[0, 0, c] (pred = anchor)
//   idx_e = argmax_c score[e, idx_{e-1}, c]
// Ties go to lower candidate index (matching torch.argmax).
Status selector_greedy_walk(
    u32 num_proposals,
    u32 top_k,
    u32 rank,
    const u32* cand_ids,
    const f32* unary_logits,
    const f32* anchor_pred_vec,
    const f32* pred_vecs,
    const f32* succ_vecs,
    const f32* hidden_proj,
    bool use_avx2,
    u32* out_path,
    u32* out_indices = nullptr);

}  // namespace wininfer::dflash2
