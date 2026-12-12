// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/moe/moe_router.hpp"

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cpu/quant_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace wininfer::moe {

namespace {

u64 resolve_expert_stride(u64 explicit_stride, u32 ggml_type_id, u64 rows, u64 cols) {
    if (explicit_stride != 0) {
        return explicit_stride;
    }
    const u64 row_bytes = cpu::ggml_row_bytes(ggml_type_id, cols);
    return row_bytes * rows;
}

}  // namespace

Status select_top_k_experts(
    const f32* logits,
    u32 num_experts,
    u32 top_k,
    bool norm_topk_prob,
    u32* out_indices,
    f32* out_weights) {
    if (logits == nullptr || out_indices == nullptr || out_weights == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "select_top_k_experts: null pointer");
    }
    if (num_experts == 0 || top_k == 0 || top_k > num_experts) {
        return Status::error(StatusCode::InvalidArgument, "select_top_k_experts: invalid num_experts or top_k");
    }

    std::vector<f32> probs(num_experts);
    cpu::softmax_f32(logits, probs.data(), num_experts);

    std::vector<std::pair<f32, u32>> scored(num_experts);
    for (u32 i = 0; i < num_experts; ++i) {
        scored[i] = {probs[i], i};
    }

    std::partial_sort(
        scored.begin(),
        scored.begin() + static_cast<std::ptrdiff_t>(top_k),
        scored.end(),
        [](const std::pair<f32, u32>& a, const std::pair<f32, u32>& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });

    f32 weight_sum = 0.0f;
    for (u32 k = 0; k < top_k; ++k) {
        out_weights[k] = scored[k].first;
        out_indices[k] = scored[k].second;
        weight_sum += scored[k].first;
    }

    if (norm_topk_prob && weight_sum > 0.0f) {
        const f32 inv_sum = 1.0f / weight_sum;
        for (u32 k = 0; k < top_k; ++k) {
            out_weights[k] *= inv_sum;
        }
    }

    return Status::ok();
}

Status run_moe_layer(
    cpu::ThreadPool& pool,
    const MoeLayerWeights& weights,
    const f32* input,
    f32* output,
    MoeWorkspace* workspace) {
    if (input == nullptr || output == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer: null input/output");
    }
    if (weights.router_weight == nullptr ||
        weights.gate_exps_data == nullptr ||
        weights.up_exps_data == nullptr ||
        weights.down_exps_data == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer: missing required weight pointers");
    }
    if (weights.hidden_size == 0 || weights.moe_intermediate_size == 0 ||
        weights.num_experts == 0 || weights.top_k == 0 || weights.top_k > weights.num_experts) {
        return Status::error(StatusCode::InvalidArgument, "run_moe_layer: invalid layer dimensions");
    }

    MoeWorkspace local_ws;
    MoeWorkspace& ws = (workspace != nullptr) ? *workspace : local_ws;
    ws.ensure(
        weights.num_experts,
        weights.top_k,
        weights.hidden_size,
        weights.moe_intermediate_size,
        weights.shared_intermediate_size);

    Status st = cpu::gemv_quant_avx2(
        pool,
        weights.router_ggml_type,
        weights.router_weight,
        input,
        ws.router_logits.data(),
        weights.num_experts,
        weights.hidden_size);
    if (!st.is_ok()) {
        return st;
    }

    st = select_top_k_experts(
        ws.router_logits.data(),
        weights.num_experts,
        weights.top_k,
        weights.norm_topk_prob,
        ws.selected_indices.data(),
        ws.selected_weights.data());
    if (!st.is_ok()) {
        return st;
    }

    const u64 gate_stride = resolve_expert_stride(
        weights.gate_expert_stride_bytes,
        weights.gate_exps_type,
        weights.moe_intermediate_size,
        weights.hidden_size);
    const u64 up_stride = resolve_expert_stride(
        weights.up_expert_stride_bytes,
        weights.up_exps_type,
        weights.moe_intermediate_size,
        weights.hidden_size);
    const u64 down_stride = resolve_expert_stride(
        weights.down_expert_stride_bytes,
        weights.down_exps_type,
        weights.hidden_size,
        weights.moe_intermediate_size);

    if (gate_stride == 0 || up_stride == 0 || down_stride == 0) {
        return Status::error(StatusCode::UnsupportedFormat, "run_moe_layer: unsupported expert tensor type");
    }

    std::memset(output, 0, sizeof(f32) * weights.hidden_size);

    for (u32 k = 0; k < weights.top_k; ++k) {
        const u32 expert_idx = ws.selected_indices[k];
        const f32 expert_weight = ws.selected_weights[k];

        const u8* w_gate = weights.gate_exps_data + static_cast<u64>(expert_idx) * gate_stride;
        const u8* w_up   = weights.up_exps_data + static_cast<u64>(expert_idx) * up_stride;
        const u8* w_down = weights.down_exps_data + static_cast<u64>(expert_idx) * down_stride;

        st = cpu::gemv_quant_avx2(
            pool,
            weights.gate_exps_type,
            w_gate,
            input,
            ws.gate_buf.data(),
            weights.moe_intermediate_size,
            weights.hidden_size);
        if (!st.is_ok()) return st;

        st = cpu::gemv_quant_avx2(
            pool,
            weights.up_exps_type,
            w_up,
            input,
            ws.up_buf.data(),
            weights.moe_intermediate_size,
            weights.hidden_size);
        if (!st.is_ok()) return st;

        cpu::swiglu_f32(
            ws.gate_buf.data(),
            ws.up_buf.data(),
            ws.act_buf.data(),
            weights.moe_intermediate_size);

        st = cpu::gemv_quant_avx2(
            pool,
            weights.down_exps_type,
            w_down,
            ws.act_buf.data(),
            ws.expert_out.data(),
            weights.hidden_size,
            weights.moe_intermediate_size);
        if (!st.is_ok()) return st;

        for (u32 i = 0; i < weights.hidden_size; ++i) {
            output[i] += expert_weight * ws.expert_out[i];
        }
    }

    if (weights.shared_gate_data != nullptr &&
        weights.shared_up_data != nullptr &&
        weights.shared_down_data != nullptr &&
        weights.shared_intermediate_size > 0) {
        st = cpu::gemv_quant_avx2(
            pool,
            weights.shared_gate_type,
            weights.shared_gate_data,
            input,
            ws.shared_gate_buf.data(),
            weights.shared_intermediate_size,
            weights.hidden_size);
        if (!st.is_ok()) return st;

        st = cpu::gemv_quant_avx2(
            pool,
            weights.shared_up_type,
            weights.shared_up_data,
            input,
            ws.shared_up_buf.data(),
            weights.shared_intermediate_size,
            weights.hidden_size);
        if (!st.is_ok()) return st;

        cpu::swiglu_f32(
            ws.shared_gate_buf.data(),
            ws.shared_up_buf.data(),
            ws.shared_act_buf.data(),
            weights.shared_intermediate_size);

        st = cpu::gemv_quant_avx2(
            pool,
            weights.shared_down_type,
            weights.shared_down_data,
            ws.shared_act_buf.data(),
            ws.expert_out.data(),
            weights.hidden_size,
            weights.shared_intermediate_size);
        if (!st.is_ok()) return st;

        f32 shared_scale = 1.0f;
        if (weights.shared_out_gate_data != nullptr) {
            f32 gate_logit = 0.0f;
            st = cpu::gemv_quant_avx2(
                pool,
                weights.shared_out_gate_type,
                weights.shared_out_gate_data,
                input,
                &gate_logit,
                1,
                weights.hidden_size);
            if (!st.is_ok()) return st;
            shared_scale = 1.0f / (1.0f + std::exp(-gate_logit));
        }

        for (u32 i = 0; i < weights.hidden_size; ++i) {
            output[i] += shared_scale * ws.expert_out[i];
        }
    }

    return Status::ok();
}

}  // namespace wininfer::moe
