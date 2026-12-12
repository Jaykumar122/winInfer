// Owner: Agent C (CPU TurboCore)

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/cpu/thread_pool.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace wininfer;
using namespace wininfer::cpu;

struct MatrixShape {
    u64 rows;
    u64 cols;
};

struct QuantSpec {
    const char* name;
    u32 type_id;
};

void run_benchmark(const QuantSpec& spec, const MatrixShape& shape, u32 threads) {
    const u64 row_bytes = ggml_row_bytes(spec.type_id, shape.cols);
    const u64 weight_bytes = shape.rows * row_bytes;
    std::vector<u8> W(static_cast<size_t>(weight_bytes), 0x3Cu);
    std::vector<f32> x(static_cast<size_t>(shape.cols), 0.25f);
    std::vector<f32> y(static_cast<size_t>(shape.rows), 0.0f);

    // Populate scales with valid non-zero fp16 values for realistic arithmetic
    if (spec.type_id == kGGMLTypeQ8_0) {
        auto* blocks = reinterpret_cast<BlockQ8_0*>(W.data());
        const u64 nb = weight_bytes / sizeof(BlockQ8_0);
        const u16 scale = fp32_to_fp16(0.05f);
        for (u64 i = 0; i < nb; ++i) {
            blocks[i].d = scale;
        }
    } else if (spec.type_id == kGGMLTypeQ4_K) {
        auto* blocks = reinterpret_cast<BlockQ4_K*>(W.data());
        const u64 nb = weight_bytes / sizeof(BlockQ4_K);
        const u16 scale = fp32_to_fp16(0.05f);
        for (u64 i = 0; i < nb; ++i) {
            blocks[i].d = scale;
            blocks[i].dmin = scale;
        }
    } else if (spec.type_id == kGGMLTypeIQ4_NL) {
        auto* blocks = reinterpret_cast<BlockIQ4_NL*>(W.data());
        const u64 nb = weight_bytes / sizeof(BlockIQ4_NL);
        const u16 scale = fp32_to_fp16(0.05f);
        for (u64 i = 0; i < nb; ++i) {
            blocks[i].d = scale;
        }
    }

    ThreadPool pool(threads, true);

    constexpr u32 kWarmup = 5;
    constexpr u32 kIters = 40;

    for (u32 i = 0; i < kWarmup; ++i) {
        (void)gemv_quant_avx2(pool, spec.type_id, W.data(), x.data(), y.data(), shape.rows, shape.cols);
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (u32 i = 0; i < kIters; ++i) {
        (void)gemv_quant_avx2(pool, spec.type_id, W.data(), x.data(), y.data(), shape.rows, shape.cols);
    }
    const auto t1 = std::chrono::steady_clock::now();

    const f64 elapsed_s = std::chrono::duration<f64>(t1 - t0).count();
    const f64 avg_s = elapsed_s / static_cast<f64>(kIters);
    const f64 latency_us = avg_s * 1.0e6;
    const f64 flops = 2.0 * static_cast<f64>(shape.rows) * static_cast<f64>(shape.cols);
    const f64 gflops = flops / (avg_s * 1.0e9);
    const f64 total_bytes = static_cast<f64>(weight_bytes)
                          + static_cast<f64>(shape.cols) * sizeof(f32)
                          + static_cast<f64>(shape.rows) * sizeof(f32);
    const f64 bw_gbs = total_bytes / (avg_s * 1.0e9);

    std::cout << std::left << std::setw(8) << spec.name
              << std::setw(12) << (std::to_string(shape.rows) + "x" + std::to_string(shape.cols))
              << std::right << std::setw(8) << threads
              << std::fixed << std::setprecision(2)
              << std::setw(14) << latency_us
              << std::setw(12) << gflops
              << std::setw(12) << bw_gbs
              << "\n";
}

}  // namespace

int main() {
    const QuantSpec specs[] = {
        {"Q4_K",   kGGMLTypeQ4_K},
        {"Q8_0",   kGGMLTypeQ8_0},
        {"IQ4_NL", kGGMLTypeIQ4_NL},
    };

    const MatrixShape shapes[] = {
        {2048, 2048},
        {2048, 512},
        {512, 2048},
    };

    const u32 thread_counts[] = {1, 2, 4, 6, 8, 10, 12};

    std::cout << "WinInfer CPU TurboCore GEMV Benchmark (Qwen4-35B-A3B shapes)\n";
    std::cout << std::left << std::setw(8) << "Type"
              << std::setw(12) << "Shape"
              << std::right << std::setw(8) << "Threads"
              << std::setw(14) << "Latency(us)"
              << std::setw(12) << "GFLOP/s"
              << std::setw(12) << "BW(GB/s)"
              << "\n";
    std::cout << std::string(66, '-') << "\n";

    for (const auto& spec : specs) {
        for (const auto& shape : shapes) {
            for (u32 t : thread_counts) {
                run_benchmark(spec, shape, t);
            }
        }
    }
    return 0;
}
