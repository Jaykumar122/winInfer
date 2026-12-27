#pragma once

#include "wininfer/core/types.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace wininfer::cuda {

struct MoeOffloadJob {
    u32 expert_idx = 0u;
    u32 offset = 0u;
    u32 count = 0u;
};

struct MoeOffloadAssign {
    u32 token_idx = 0u;
    f32 weight = 0.0f;
};

struct MoeOffloadQ8K {
    f32 d = 0.0f;
    i8 qs[256]{};
    i16 bsums[16]{};
};
static_assert(sizeof(MoeOffloadQ8K) == 292, "MoeOffloadQ8K must match LocalBlockQ8K (292 bytes)");

// Heterogeneous idle-GPU Q4_K routed-expert offloader for MoE prefill chunks.
// Uses a tiny (~6.1 MiB) double-buffered VRAM staging arena + 1 persistent feeder thread
// to stream and compute the heaviest routed experts (highest token reuse) in parallel
// with CPU workers processing the remaining lighter experts.
class GpuMoeOffload {
public:
    static constexpr u32 kSlots = 4u;
    static constexpr u32 kMaxBatchM = 256u;
    static constexpr u32 kMaxTokensPerExpertTile = 256u;

    GpuMoeOffload() = default;
    ~GpuMoeOffload();

    GpuMoeOffload(const GpuMoeOffload&) = delete;
    GpuMoeOffload& operator=(const GpuMoeOffload&) = delete;

    // Lazily initializes staging buffers and starts the persistent worker thread.
    // Returns false if VRAM budget or CUDA allocation fails (caller falls back to CPU).
    bool ensure_init(u32 hidden_size, u32 moe_inter, u64 max_expert_bytes);
    void shutdown();

    bool is_ready() const noexcept { return initialized_; }

    // Launches async offloading of `num_jobs` experts into `host_out_batch` [batch_m, hidden].
    // All pointers must remain valid until `finish()` returns.
    // `shared_event` (optional cudaEvent_t) gates compute until GPU shared_expert finishes.
    bool launch_async(const u8* gate_exps, u64 gate_stride,
                      const u8* up_exps, u64 up_stride,
                      const u8* down_exps, u64 down_stride,
                      const MoeOffloadQ8K* q8k_inputs,
                      const MoeOffloadJob* jobs, u32 num_jobs,
                      const MoeOffloadAssign* assigns, u32 total_assigns,
                      u32 batch_m, u32 hidden, u32 moe_inter,
                      f32* host_out_batch,
                      void* shared_wait_event = nullptr);

    // Waits for the in-flight offload batch to complete and copy results to `host_out_batch`.
    bool finish();

private:
    void worker_loop();
    void stager_loop();
    bool execute_pending();

    bool initialized_ = false;
    u32 max_hidden_ = 0u;
    u32 max_moe_inter_ = 0u;
    u64 max_exp_bytes_ = 0u;

    void* s_copy_ = nullptr;
    void* s_comp_ = nullptr;
    void* ev_copy_[kSlots]{};
    void* ev_done_[kSlots]{};
    void* ev_all_ = nullptr;

    void* d_arena_ = nullptr;
    u8* d_exp_[kSlots]{};
    MoeOffloadQ8K* d_q8k_in_ = nullptr;
    f32* d_act_f32_[kSlots]{};
    MoeOffloadQ8K* d_act_q8k_[kSlots]{};
    u32* d_tok_idx_[kSlots]{};
    f32* d_tok_w_[kSlots]{};
    f32* d_gpu_out_ = nullptr;

    u8* h_exp_pin_[kSlots]{};
    MoeOffloadQ8K* h_q8k_in_pin_ = nullptr;
    u32* h_tok_idx_pin_[kSlots]{};
    f32* h_tok_w_pin_[kSlots]{};
    f32* h_out_pin_ = nullptr;

    // Pending work descriptor
    struct WorkDesc {
        const u8* gate_exps = nullptr;
        u64 gate_stride = 0u;
        const u8* up_exps = nullptr;
        u64 up_stride = 0u;
        const u8* down_exps = nullptr;
        u64 down_stride = 0u;
        const MoeOffloadQ8K* q8k_inputs = nullptr;
        const MoeOffloadJob* jobs = nullptr;
        u32 num_jobs = 0u;
        const MoeOffloadAssign* assigns = nullptr;
        u32 total_assigns = 0u;
        u32 batch_m = 0u;
        u32 hidden = 0u;
        u32 moe_inter = 0u;
        f32* host_out_batch = nullptr;
        void* shared_wait_event = nullptr;
    };

    struct StageDesc {
        u8* dst_a = nullptr;
        const u8* src_a = nullptr;
        size_t bytes_a = 0u;
        u8* dst_b = nullptr;
        const u8* src_b = nullptr;
        size_t bytes_b = 0u;
    };

    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread worker_;
    std::thread stager_;
    std::mutex stage_mtx_;
    std::condition_variable cv_stage_;
    std::atomic<u64> stage_gen_{0u};
    std::atomic<u64> stage_done_gen_{0u};
    std::atomic<bool> stage_sleeping_{false};
    StageDesc stage_desc_{};
    bool stage_stop_ = false;
    std::atomic<bool> work_ready_{false};
    std::atomic<bool> stop_atomic_{false};
    bool stop_ = false;
    bool has_work_ = false;
    bool in_flight_ = false;
    bool last_ok_ = true;
    WorkDesc pending_{};
};

} // namespace wininfer::cuda
