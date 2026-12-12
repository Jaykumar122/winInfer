// Owner: Agent F (CUDA and Hybrid Scheduling)
// Benchmark: PCIe Bandwidth, Kernel Launch Overhead, and End-to-End Qwen4 Resident GEMV (Q8_0/BF16/F32)

#include "wininfer/cuda/cuda_backend.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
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

u64 tensor_bytes_for_type(u32 ggml_type_id, u32 rows, u32 cols) {
    const u64 elements = static_cast<u64>(rows) * cols;
    switch (ggml_type_id) {
        case kGgmlTypeF32:
            return elements * sizeof(f32);
        case kGgmlTypeF16:
        case kGgmlTypeBF16:
            return elements * sizeof(u16);
        case kGgmlTypeQ8_0:
            return (elements / kQ8_0BlockSize) * sizeof(BlockQ8_0);
        case kGgmlTypeQ4_K:
            return (elements / kQ4_KBlockSize) * sizeof(BlockQ4_K);
        default:
            return 0;
    }
}

void bench_resident_gemv_shape(CudaBackend& backend,
                               const char* label,
                               u32 ggml_type_id,
                               u32 rows,
                               u32 cols,
                               int iters) {
    const u64 weight_bytes = tensor_bytes_for_type(ggml_type_id, rows, cols);
    if (weight_bytes == 0 || !backend.can_allocate_vram(weight_bytes)) {
        std::cout << "  [SKIP] " << label << " (" << rows << "x" << cols
                  << "): insufficient VRAM budget\n";
        return;
    }

    auto d_w = backend.allocate_vram(weight_bytes);
    if (!d_w.is_ok()) {
        std::cout << "  [SKIP] " << label << ": " << d_w.status().message() << "\n";
        return;
    }

    // Zero-fill weight bytes on device via pinned or pageable buffer
    std::vector<u8> h_zero(static_cast<size_t>(weight_bytes), 0);
    backend.copy_h2d_sync(d_w.value().ptr, h_zero.data(), weight_bytes);

    std::vector<f32> h_x(cols, 0.25f);
    std::vector<f32> h_y(rows, 0.0f);

    // Warmup
    Status st = backend.gemv_resident_sync(
        d_w.value(), ggml_type_id, h_x.data(), h_y.data(), rows, cols);
    if (!st.is_ok()) {
        std::cout << "  [ERR] " << label << ": " << st.message() << "\n";
        backend.free_vram(d_w.value());
        return;
    }

    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        backend.gemv_resident_sync(
            d_w.value(), ggml_type_id, h_x.data(), h_y.data(), rows, cols);
    }
    const auto t1 = Clock::now();

    const f64 avg_ms = elapsed_ms(t0, t1) / iters;
    const f64 gbps = (static_cast<f64>(weight_bytes) / (avg_ms * 1.0e6));

    std::cout << "  " << std::left << std::setw(26) << label << " | " << std::right << std::setw(6)
              << rows << " x " << std::setw(4) << cols << " | " << std::fixed
              << std::setprecision(2) << std::setw(6) << (static_cast<f64>(weight_bytes) / (1024.0 * 1024.0))
              << " MiB | " << std::setprecision(3) << std::setw(7) << avg_ms << " ms | "
              << std::setprecision(1) << std::setw(6) << gbps << " GB/s\n";

    backend.free_vram(d_w.value());
}

void bench_batch_vs_single_q8_0(CudaBackend& backend,
                                const char* label,
                                u32 rows,
                                u32 cols,
                                int iters) {
    const u64 weight_bytes = tensor_bytes_for_type(kGgmlTypeQ8_0, rows, cols);
    if (!backend.can_allocate_vram(weight_bytes)) {
        std::cout << "  [SKIP] " << label << ": insufficient VRAM budget\n";
        return;
    }

    auto d_w = backend.allocate_vram(weight_bytes);
    if (!d_w.is_ok()) {
        return;
    }

    std::vector<u8> h_zero(static_cast<size_t>(weight_bytes), 0);
    backend.copy_h2d_sync(d_w.value().ptr, h_zero.data(), weight_bytes);

    std::vector<f32> h_X2(static_cast<size_t>(2) * cols, 0.25f);
    std::vector<f32> h_Y2(static_cast<size_t>(2) * rows, 0.0f);

    // Warmup M=1 and M=2
    backend.gemv_resident_sync(d_w.value(), kGgmlTypeQ8_0, h_X2.data(), h_Y2.data(), rows, cols);
    backend.gemm_resident_batch_sync(
        d_w.value(), kGgmlTypeQ8_0, h_X2.data(), h_Y2.data(), 2, rows, cols);

    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        backend.gemv_resident_sync(
            d_w.value(), kGgmlTypeQ8_0, h_X2.data(), h_Y2.data(), rows, cols);
    }
    auto t1 = Clock::now();
    const f64 m1_ms = elapsed_ms(t0, t1) / iters;

    t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        backend.gemm_resident_batch_sync(
            d_w.value(), kGgmlTypeQ8_0, h_X2.data(), h_Y2.data(), 2, rows, cols);
    }
    t1 = Clock::now();
    const f64 m2_ms = elapsed_ms(t0, t1) / iters;

    const f64 eff_bw_m2 = (static_cast<f64>(weight_bytes) / (m2_ms * 1.0e6));
    std::cout << "  " << std::left << std::setw(26) << label << " | M=1: " << std::fixed
              << std::setprecision(3) << std::setw(6) << m1_ms << " ms | M=2: " << std::setw(6)
              << m2_ms << " ms | ratio: " << std::setprecision(2) << (m2_ms / m1_ms)
              << "x | W-BW@M=2: " << std::setprecision(1) << eff_bw_m2 << " GB/s\n";

    backend.free_vram(d_w.value());
}

void bench_gemv_cpu_baseline(u32 rows, u32 cols) {
    constexpr int kCpuIters = 5;
    std::vector<f32> h_w(static_cast<size_t>(rows) * cols, 0.01f);
    std::vector<f32> h_x(cols, 0.5f);
    std::vector<f32> h_y(rows, 0.0f);

    cpu_gemv_f32_scalar(h_w.data(), h_x.data(), h_y.data(), rows, cols);
    const auto c0 = Clock::now();
    for (int i = 0; i < kCpuIters; ++i) {
        cpu_gemv_f32_scalar(h_w.data(), h_x.data(), h_y.data(), rows, cols);
    }
    const auto c1 = Clock::now();
    const f64 cpu_ms = elapsed_ms(c0, c1) / kCpuIters;
    std::cout << "  CPU F32 scalar (" << rows << " x " << cols << "): " << std::fixed
              << std::setprecision(3) << cpu_ms << " ms\n";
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

        std::cout << "\n--- End-to-End Resident GEMV (H2D x + Kernel + D2H y + Sync) ---\n";
        bench_resident_gemv_shape(backend, "output.weight (Q8_0)", kGgmlTypeQ8_0, 248320, 2048, 10);
        bench_resident_gemv_shape(backend, "attn_qkv_gate (Q8_0)", kGgmlTypeQ8_0, 12288, 2048, 30);
        bench_resident_gemv_shape(backend, "ssm_out (Q8_0)", kGgmlTypeQ8_0, 2048, 4096, 50);
        bench_resident_gemv_shape(backend, "attn_q (Q8_0)", kGgmlTypeQ8_0, 8192, 2048, 30);
        bench_resident_gemv_shape(backend, "proj_2048x512 (Q8_0)", kGgmlTypeQ8_0, 2048, 512, 50);
        bench_resident_gemv_shape(backend, "proj_8192x256 (BF16)", kGgmlTypeBF16, 8192, 256, 50);
        bench_resident_gemv_shape(backend, "proj_260x8192 (BF16)", kGgmlTypeBF16, 260, 8192, 50);
        bench_resident_gemv_shape(backend, "proj_2048x64 (BF16)", kGgmlTypeBF16, 2048, 64, 50);
        bench_resident_gemv_shape(backend, "ssm_beta_alpha (BF16)", kGgmlTypeBF16, 64, 2048, 50);
        bench_resident_gemv_shape(backend, "dense_2048x2048 (F32)", kGgmlTypeF32, 2048, 2048, 50);

        std::cout << "\n--- Batched MTP Verify (M=2 vs M=1, Q8_0 dp4a) ---\n";
        bench_batch_vs_single_q8_0(backend, "output.weight (Q8_0)", 248320, 2048, 10);
        bench_batch_vs_single_q8_0(backend, "attn_qkv_gate (Q8_0)", 12288, 2048, 30);
    } else {
        std::cout << "WinInfer GPU Benchmark | CUDA unavailable (" << st.message()
                  << "), running CPU-only baseline.\n";
    }

    std::cout << "\n--- CPU Scalar Baseline ---\n";
    bench_gemv_cpu_baseline(2048, 2048);
    bench_gemv_cpu_baseline(2048, 512);
    return 0;
}
