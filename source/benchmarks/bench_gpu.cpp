// Owner: Agent F (CUDA and Hybrid Scheduling)
// Benchmark: PCIe Bandwidth (Pinned vs Pageable), Kernel Launch Overhead, and Qwen4 GEMV (GPU vs CPU)

#include "wininfer/cuda/cuda_backend.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using namespace wininfer;
using namespace wininfer::cuda;
using Clock = std::chrono::steady_clock;

f64 elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<f64, std::milli>(end - start).count();
}

void cpu_gemv_f32_scalar(
    const f32* weight, const f32* x, f32* y, u32 rows, u32 cols) {
    for (u32 r = 0; r < rows; ++r) {
        f32 sum = 0.0f;
        const f32* w_row = weight + static_cast<u64>(r) * cols;
        for (u32 c = 0; c < cols; ++c) {
            sum += w_row[c] * x[c];
        }
        y[r] = sum;
    }
}

void bench_pcie_bandwidth(CudaBackend& backend) {
    constexpr u64 kTransferBytes = 16ULL * 1024ULL * 1024ULL;
    constexpr int kIters = 20;

    auto d_buf = backend.allocate_vram(kTransferBytes);
    auto h_pinned = backend.allocate_pinned(kTransferBytes);
    if (!d_buf.is_ok() || !h_pinned.is_ok()) {
        std::cout << "[WARN] Skipping PCIe benchmark (allocation failed).\n";
        return;
    }

    std::vector<u8> h_pageable(static_cast<size_t>(kTransferBytes), 0xA5);
    std::memset(h_pinned.value().ptr, 0x5A, static_cast<size_t>(kTransferBytes));

    // Warmup
    backend.copy_h2d_sync(d_buf.value().ptr, h_pinned.value().ptr, kTransferBytes);
    backend.copy_d2h_sync(h_pinned.value().ptr, d_buf.value().ptr, kTransferBytes);

    auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        backend.copy_h2d_sync(d_buf.value().ptr, h_pinned.value().ptr, kTransferBytes);
    }
    auto t1 = Clock::now();
    const f64 pinned_h2d_ms = elapsed_ms(t0, t1) / kIters;

    t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        backend.copy_d2h_sync(h_pinned.value().ptr, d_buf.value().ptr, kTransferBytes);
    }
    t1 = Clock::now();
    const f64 pinned_d2h_ms = elapsed_ms(t0, t1) / kIters;

    t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        backend.copy_h2d_sync(d_buf.value().ptr, h_pageable.data(), kTransferBytes);
    }
    t1 = Clock::now();
    const f64 pageable_h2d_ms = elapsed_ms(t0, t1) / kIters;

    t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        backend.copy_d2h_sync(h_pageable.data(), d_buf.value().ptr, kTransferBytes);
    }
    t1 = Clock::now();
    const f64 pageable_d2h_ms = elapsed_ms(t0, t1) / kIters;

    const f64 mb = static_cast<f64>(kTransferBytes) / (1024.0 * 1024.0);
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n--- PCIe Bandwidth (" << mb << " MiB) ---\n";
    std::cout << "  Pinned   H2D: " << (mb / (pinned_h2d_ms / 1000.0)) / 1024.0 << " GiB/s ("
              << pinned_h2d_ms << " ms)\n";
    std::cout << "  Pinned   D2H: " << (mb / (pinned_d2h_ms / 1000.0)) / 1024.0 << " GiB/s ("
              << pinned_d2h_ms << " ms)\n";
    std::cout << "  Pageable H2D: " << (mb / (pageable_h2d_ms / 1000.0)) / 1024.0 << " GiB/s ("
              << pageable_h2d_ms << " ms)\n";
    std::cout << "  Pageable D2H: " << (mb / (pageable_d2h_ms / 1000.0)) / 1024.0 << " GiB/s ("
              << pageable_d2h_ms << " ms)\n";

    backend.free_vram(d_buf.value());
    backend.free_pinned(h_pinned.value());
}

void bench_kernel_launch_overhead(CudaBackend& backend) {
    constexpr int kIters = 200;
    auto d_w = backend.allocate_vram(32 * sizeof(f32));
    auto d_x = backend.allocate_vram(32 * sizeof(f32));
    auto d_y = backend.allocate_vram(sizeof(f32));
    if (!d_w.is_ok() || !d_x.is_ok() || !d_y.is_ok()) {
        return;
    }

    // Warmup
    backend.gemv_f32(static_cast<const f32*>(d_w.value().ptr),
                     static_cast<const f32*>(d_x.value().ptr),
                     static_cast<f32*>(d_y.value().ptr),
                     1,
                     32);
    backend.synchronize();

    const auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        backend.gemv_f32(static_cast<const f32*>(d_w.value().ptr),
                         static_cast<const f32*>(d_x.value().ptr),
                         static_cast<f32*>(d_y.value().ptr),
                         1,
                         32);
    }
    backend.synchronize();
    const auto t1 = Clock::now();

    const f64 avg_us = (elapsed_ms(t0, t1) * 1000.0) / kIters;
    std::cout << "\n--- Kernel Launch Overhead ---\n";
    std::cout << "  Async queue + sync avg: " << std::fixed << std::setprecision(2) << avg_us
              << " us/launch\n";

    backend.free_vram(d_w.value());
    backend.free_vram(d_x.value());
    backend.free_vram(d_y.value());
}

void bench_gemv_dim(CudaBackend* backend, u32 rows, u32 cols) {
    constexpr int kCpuIters = 5;
    constexpr int kGpuIters = 50;

    std::vector<f32> h_w(static_cast<size_t>(rows) * cols, 0.01f);
    std::vector<f32> h_x(cols, 0.5f);
    std::vector<f32> h_y(rows, 0.0f);

    // CPU scalar reference timing
    cpu_gemv_f32_scalar(h_w.data(), h_x.data(), h_y.data(), rows, cols);
    const auto c0 = Clock::now();
    for (int i = 0; i < kCpuIters; ++i) {
        cpu_gemv_f32_scalar(h_w.data(), h_x.data(), h_y.data(), rows, cols);
    }
    const auto c1 = Clock::now();
    const f64 cpu_ms = elapsed_ms(c0, c1) / kCpuIters;

    std::cout << "\n--- GEMV F32 (" << rows << " x " << cols << ") ---\n";
    std::cout << "  CPU (scalar): " << std::fixed << std::setprecision(3) << cpu_ms << " ms\n";

    if (backend != nullptr && backend->is_available()) {
        auto d_w = backend->allocate_vram(h_w.size() * sizeof(f32));
        auto d_x = backend->allocate_vram(h_x.size() * sizeof(f32));
        auto d_y = backend->allocate_vram(h_y.size() * sizeof(f32));
        if (d_w.is_ok() && d_x.is_ok() && d_y.is_ok()) {
            backend->copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes);
            backend->copy_h2d_sync(d_x.value().ptr, h_x.data(), d_x.value().bytes);

            // Warmup
            backend->gemv_f32(static_cast<const f32*>(d_w.value().ptr),
                              static_cast<const f32*>(d_x.value().ptr),
                              static_cast<f32*>(d_y.value().ptr),
                              rows,
                              cols);
            backend->synchronize();

            const auto g0 = Clock::now();
            for (int i = 0; i < kGpuIters; ++i) {
                backend->gemv_f32(static_cast<const f32*>(d_w.value().ptr),
                                  static_cast<const f32*>(d_x.value().ptr),
                                  static_cast<f32*>(d_y.value().ptr),
                                  rows,
                                  cols);
            }
            backend->synchronize();
            const auto g1 = Clock::now();
            const f64 gpu_ms = elapsed_ms(g0, g1) / kGpuIters;
            std::cout << "  GPU (resident): " << std::fixed << std::setprecision(3) << gpu_ms
                      << " ms  (speedup vs CPU scalar: " << std::setprecision(2)
                      << (cpu_ms / gpu_ms) << "x)\n";
        }
        if (d_w.is_ok()) backend->free_vram(d_w.value());
        if (d_x.is_ok()) backend->free_vram(d_x.value());
        if (d_y.is_ok()) backend->free_vram(d_y.value());
    }
}

}  // namespace

int main() {
    CudaBackend backend;
    const Status st = backend.initialize(0, CudaBackend::kDefaultWddmVramCapBytes);
    if (st.is_ok() && backend.is_available()) {
        const auto& info = backend.device_info();
        std::cout << "WinInfer GPU Benchmark | Device: " << info.name << " (SM "
                  << info.compute_major << "." << info.compute_minor << ", Budget "
                  << (info.budget_vram_bytes / (1024 * 1024)) << " MiB)\n";
        bench_pcie_bandwidth(backend);
        bench_kernel_launch_overhead(backend);
    } else {
        std::cout << "WinInfer GPU Benchmark | CUDA unavailable (" << st.message()
                  << "), running CPU-only baseline.\n";
    }

    // Qwen4 dimensions
    bench_gemv_dim(backend.is_available() ? &backend : nullptr, 2048, 2048);
    bench_gemv_dim(backend.is_available() ? &backend : nullptr, 2048, 512);
    return 0;
}
