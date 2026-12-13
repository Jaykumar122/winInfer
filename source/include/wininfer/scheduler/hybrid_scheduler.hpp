#pragma once
// Owner: Agent F (CUDA and Hybrid Scheduling)
// Adaptive CPU/GPU Hybrid Scheduler

#include "wininfer/core/types.hpp"
#include "wininfer/cuda/cuda_backend.hpp"

#include <mutex>
#include <string>
#include <unordered_map>

namespace wininfer::scheduler {

// Campaign 013: TDP-aware execution policy for laptop CPU/GPU contention management.
enum class ExecutionPolicy : u8 {
    CpuOnly = 0,       // Always select CPU (avoids GPU TDP contention during prefill)
    ForcedHybrid = 1,  // Always prefer GPU when resident/available
    Adaptive = 2,      // Cost-model + TDP contention penalty + hysteresis
    Deterministic = 3  // Fixed threshold without online EMA adaptation
};

struct SchedulerConfig {
    // Initial throughput and bandwidth baselines (calibrated at runtime via EMA)
    f64 cpu_gflops = 40.0;              // Measured AVX2 CPU effective throughput
    f64 gpu_gflops = 1200.0;            // GTX 1650 effective throughput
    f64 pcie_h2d_gbps = 10.0;           // PCIe 3.0 x8/x16 pinned H2D/D2H bandwidth (GB/s)
    f64 gpu_launch_overhead_ms = 0.015; // CUDA kernel launch overhead
    f64 ema_alpha = 0.2;                // Exponential moving average smoothing factor
    u64 min_flops_for_gpu = 65536;      // Avoid GPU dispatch for tiny ops
    ExecutionPolicy policy = ExecutionPolicy::Adaptive;
    f64 tdp_contention_penalty = 1.35;  // Multiplier on GPU cost when sharing laptop TDP envelope
    u32 cpu_prefill_batch_threshold = 8; // Default batch_m threshold for Deterministic policy
    u32 hysteresis_ops = 16;            // Cooldown count between backend switches
};

struct PlacementDecision {
    DeviceType device = DeviceType::CPU;
    f64 estimated_cpu_ms = 0.0;
    f64 estimated_gpu_ms = 0.0;
    std::string reason;
};

class HybridScheduler {
public:
    explicit HybridScheduler(const cuda::CudaBackend* cuda_backend = nullptr,
                             SchedulerConfig config = {});

    void set_cuda_backend(const cuda::CudaBackend* cuda_backend) noexcept;

    PlacementDecision decide_placement(const std::string& op_name,
                                       u64 bytes_h2d,
                                       u64 flops,
                                       bool resident_on_gpu,
                                       u64 required_vram_bytes = 0,
                                       u64 bytes_d2h = 0) const;

    f64 estimate_cpu_ms(const std::string& op_name, u64 flops) const;
    f64 estimate_gpu_ms(const std::string& op_name,
                        u64 bytes_h2d,
                        u64 flops,
                        bool resident_on_gpu,
                        u64 bytes_d2h = 0) const;

    void record_cpu_measurement(const std::string& op_name, u64 flops, f64 elapsed_ms);
    void record_gpu_measurement(const std::string& op_name,
                                u64 flops,
                                f64 kernel_ms,
                                u64 bytes_h2d = 0,
                                f64 h2d_ms = 0.0,
                                u64 bytes_d2h = 0,
                                f64 d2h_ms = 0.0);

    f64 cpu_gflops() const;
    f64 gpu_gflops() const;
    f64 pcie_bandwidth_gbps() const;

private:
    struct OpStats {
        f64 ema_ms = 0.0;
        u64 last_flops = 0;
        u64 sample_count = 0;
    };

    const cuda::CudaBackend* cuda_backend_ = nullptr;
    SchedulerConfig config_{};

    mutable std::mutex mutex_;
    f64 cpu_gflops_ = 40.0;
    f64 gpu_gflops_ = 1200.0;
    f64 pcie_gbps_ = 10.0;
    std::unordered_map<std::string, OpStats> cpu_op_stats_;
    std::unordered_map<std::string, OpStats> gpu_op_stats_;
};

}  // namespace wininfer::scheduler
