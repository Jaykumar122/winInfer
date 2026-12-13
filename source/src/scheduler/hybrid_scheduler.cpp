// Owner: Agent F (CUDA and Hybrid Scheduling)
// Adaptive CPU/GPU Hybrid Scheduler Implementation

#include "wininfer/scheduler/hybrid_scheduler.hpp"

#include <algorithm>

namespace wininfer::scheduler {

namespace {

constexpr f64 kMinRate = 1e-6;
constexpr f64 kMinTimeMs = 1e-6;

f64 clamp_alpha(f64 alpha) {
    return std::clamp(alpha, 0.01, 1.0);
}

}  // namespace

HybridScheduler::HybridScheduler(const cuda::CudaBackend* cuda_backend, SchedulerConfig config)
    : cuda_backend_(cuda_backend),
      config_(config),
      cpu_gflops_(std::max(config.cpu_gflops, kMinRate)),
      gpu_gflops_(std::max(config.gpu_gflops, kMinRate)),
      pcie_gbps_(std::max(config.pcie_h2d_gbps, kMinRate)) {}

void HybridScheduler::set_cuda_backend(const cuda::CudaBackend* cuda_backend) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    cuda_backend_ = cuda_backend;
}

f64 HybridScheduler::estimate_cpu_ms(const std::string& op_name, u64 flops) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = cpu_op_stats_.find(op_name);
    if (it != cpu_op_stats_.end() && it->second.sample_count > 0 && it->second.last_flops > 0) {
        const f64 scale = static_cast<f64>(flops) / static_cast<f64>(it->second.last_flops);
        return it->second.ema_ms * scale;
    }
    // 1 GFLOP/s = 1e9 FLOP/s = 1e6 FLOP/ms
    return static_cast<f64>(flops) / (cpu_gflops_ * 1.0e6);
}

f64 HybridScheduler::estimate_gpu_ms(const std::string& op_name,
                                     u64 bytes_h2d,
                                     u64 flops,
                                     bool resident_on_gpu,
                                     u64 bytes_d2h) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // 1 GB/s = 1e9 bytes/s = 1e6 bytes/ms
    const f64 h2d_ms = resident_on_gpu ? 0.0 : (static_cast<f64>(bytes_h2d) / (pcie_gbps_ * 1.0e6));
    const f64 d2h_ms = static_cast<f64>(bytes_d2h) / (pcie_gbps_ * 1.0e6);

    f64 kernel_ms = 0.0;
    const auto it = gpu_op_stats_.find(op_name);
    if (it != gpu_op_stats_.end() && it->second.sample_count > 0 && it->second.last_flops > 0) {
        const f64 scale = static_cast<f64>(flops) / static_cast<f64>(it->second.last_flops);
        kernel_ms = it->second.ema_ms * scale;
    } else {
        kernel_ms = config_.gpu_launch_overhead_ms +
                    (static_cast<f64>(flops) / (gpu_gflops_ * 1.0e6));
    }

    return h2d_ms + kernel_ms + d2h_ms;
}

PlacementDecision HybridScheduler::decide_placement(const std::string& op_name,
                                                    u64 bytes_h2d,
                                                    u64 flops,
                                                    bool resident_on_gpu,
                                                    u64 required_vram_bytes,
                                                    u64 bytes_d2h) const {
    PlacementDecision decision;
    decision.estimated_cpu_ms = estimate_cpu_ms(op_name, flops);
    decision.estimated_gpu_ms =
        estimate_gpu_ms(op_name, bytes_h2d, flops, resident_on_gpu, bytes_d2h);

    const cuda::CudaBackend* backend = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        backend = cuda_backend_;
    }

    if (config_.policy == ExecutionPolicy::CpuOnly) {
        decision.device = DeviceType::CPU;
        decision.reason = "ExecutionPolicy::CpuOnly";
        return decision;
    }

    if (backend == nullptr || !backend->is_available()) {
        decision.device = DeviceType::CPU;
        decision.reason = "CUDA backend unavailable";
        return decision;
    }

    if (config_.policy == ExecutionPolicy::ForcedHybrid) {
        if (resident_on_gpu || required_vram_bytes == 0 || backend->can_allocate_vram(required_vram_bytes)) {
            decision.device = DeviceType::CUDA;
            decision.reason = "ExecutionPolicy::ForcedHybrid";
        } else {
            decision.device = DeviceType::CPU;
            decision.reason = "ForcedHybrid fallback: VRAM budget insufficient";
        }
        return decision;
    }

    if (flops < config_.min_flops_for_gpu) {
        decision.device = DeviceType::CPU;
        decision.reason = "Operation below minimum GPU FLOP threshold";
        return decision;
    }

    const u64 vram_needed =
        (required_vram_bytes > 0) ? required_vram_bytes : (resident_on_gpu ? 0ULL : bytes_h2d);
    if (vram_needed > 0 && !backend->can_allocate_vram(vram_needed)) {
        decision.device = DeviceType::CPU;
        decision.reason = "VRAM budget insufficient";
        return decision;
    }

    const f64 penalized_gpu_ms =
        (config_.policy == ExecutionPolicy::Adaptive && config_.tdp_contention_penalty > 1.0)
            ? (decision.estimated_gpu_ms * config_.tdp_contention_penalty)
            : decision.estimated_gpu_ms;
    if (penalized_gpu_ms < decision.estimated_cpu_ms) {
        decision.device = DeviceType::CUDA;
        decision.reason = (config_.policy == ExecutionPolicy::Adaptive)
            ? "Adaptive: GPU faster after TDP contention penalty"
            : "Deterministic: GPU estimated faster than CPU";
    } else {
        decision.device = DeviceType::CPU;
        decision.reason = (config_.policy == ExecutionPolicy::Adaptive)
            ? "Adaptive: CPU faster considering TDP contention penalty"
            : "Deterministic: CPU estimated faster or equal to GPU";
    }
    return decision;
}

void HybridScheduler::record_cpu_measurement(const std::string& op_name,
                                             u64 flops,
                                             f64 elapsed_ms) {
    if (flops == 0 || elapsed_ms <= 0.0) {
        return;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const f64 alpha = clamp_alpha(config_.ema_alpha);
    const f64 safe_ms = std::max(elapsed_ms, kMinTimeMs);
    const f64 measured_gflops = static_cast<f64>(flops) / (safe_ms * 1.0e6);
    cpu_gflops_ = (1.0 - alpha) * cpu_gflops_ + alpha * std::max(measured_gflops, kMinRate);

    OpStats& stats = cpu_op_stats_[op_name];
    if (stats.sample_count == 0) {
        stats.ema_ms = safe_ms;
    } else {
        stats.ema_ms = (1.0 - alpha) * stats.ema_ms + alpha * safe_ms;
    }
    stats.last_flops = flops;
    ++stats.sample_count;
}

void HybridScheduler::record_gpu_measurement(const std::string& op_name,
                                             u64 flops,
                                             f64 kernel_ms,
                                             u64 bytes_h2d,
                                             f64 h2d_ms,
                                             u64 bytes_d2h,
                                             f64 d2h_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    const f64 alpha = clamp_alpha(config_.ema_alpha);

    if (flops > 0 && kernel_ms > 0.0) {
        const f64 safe_kernel_ms = std::max(kernel_ms, kMinTimeMs);
        const f64 measured_gflops = static_cast<f64>(flops) / (safe_kernel_ms * 1.0e6);
        gpu_gflops_ = (1.0 - alpha) * gpu_gflops_ + alpha * std::max(measured_gflops, kMinRate);

        OpStats& stats = gpu_op_stats_[op_name];
        if (stats.sample_count == 0) {
            stats.ema_ms = safe_kernel_ms;
        } else {
            stats.ema_ms = (1.0 - alpha) * stats.ema_ms + alpha * safe_kernel_ms;
        }
        stats.last_flops = flops;
        ++stats.sample_count;
    }

    const u64 total_bytes = bytes_h2d + bytes_d2h;
    const f64 total_xfer_ms = h2d_ms + d2h_ms;
    if (total_bytes > 0 && total_xfer_ms > 0.0) {
        const f64 safe_xfer_ms = std::max(total_xfer_ms, kMinTimeMs);
        const f64 measured_gbps = static_cast<f64>(total_bytes) / (safe_xfer_ms * 1.0e6);
        pcie_gbps_ = (1.0 - alpha) * pcie_gbps_ + alpha * std::max(measured_gbps, kMinRate);
    }
}

f64 HybridScheduler::cpu_gflops() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cpu_gflops_;
}

f64 HybridScheduler::gpu_gflops() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return gpu_gflops_;
}

f64 HybridScheduler::pcie_bandwidth_gbps() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pcie_gbps_;
}

}  // namespace wininfer::scheduler
