// Owner: Agent F (CUDA and Hybrid Scheduling)
// Unit Tests for Optional CUDA Backend (SM 7.5 Kernels + Resident GEMV) and Hybrid Scheduler

#include "wininfer/cuda/cuda_backend.hpp"
#include "wininfer/scheduler/hybrid_scheduler.hpp"
#include "test_assert.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

using namespace wininfer;
using namespace wininfer::cuda;
using namespace wininfer::scheduler;

void get_scale_min_k4_ref(int j, const u8* q, u8& sc, u8& m) {
    if (j < 4) {
        sc = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        sc = static_cast<u8>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<u8>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void cpu_gemv_f32_ref(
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

void cpu_vec_dot_f16_ref(
    const u16* weight, const f32* x, f32* y, u32 rows, u32 cols) {
    for (u32 r = 0; r < rows; ++r) {
        f32 sum = 0.0f;
        const u16* w_row = weight + static_cast<u64>(r) * cols;
        for (u32 c = 0; c < cols; ++c) {
            sum += fp16_to_fp32(w_row[c]) * x[c];
        }
        y[r] = sum;
    }
}

void cpu_vec_dot_bf16_ref(
    const u16* weight, const f32* x, f32* y, u32 rows, u32 cols) {
    for (u32 r = 0; r < rows; ++r) {
        f32 sum = 0.0f;
        const u16* w_row = weight + static_cast<u64>(r) * cols;
        for (u32 c = 0; c < cols; ++c) {
            sum += bf16_to_fp32(w_row[c]) * x[c];
        }
        y[r] = sum;
    }
}

void cpu_vec_dot_q4_0_ref(
    const BlockQ4_0* weight, const f32* x, f32* y, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ4_0BlockSize;
    for (u32 r = 0; r < rows; ++r) {
        f32 sum = 0.0f;
        const BlockQ4_0* row_blocks = weight + static_cast<u64>(r) * num_blocks;
        for (u32 b = 0; b < num_blocks; ++b) {
            const f32 d = fp16_to_fp32(row_blocks[b].d);
            const u32 x_base = b * kQ4_0BlockSize;
            for (u32 j = 0; j < 16; ++j) {
                const u8 q_byte = row_blocks[b].qs[j];
                const f32 q0 = static_cast<f32>(static_cast<i32>(q_byte & 0x0Fu) - 8);
                const f32 q1 = static_cast<f32>(static_cast<i32>((q_byte >> 4) & 0x0Fu) - 8);
                sum += d * (q0 * x[x_base + j] + q1 * x[x_base + 16 + j]);
            }
        }
        y[r] = sum;
    }
}

void cpu_vec_dot_q8_0_ref(
    const BlockQ8_0* weight, const f32* x, f32* y, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ8_0BlockSize;
    for (u32 r = 0; r < rows; ++r) {
        f32 sum = 0.0f;
        const BlockQ8_0* row_blocks = weight + static_cast<u64>(r) * num_blocks;
        for (u32 b = 0; b < num_blocks; ++b) {
            const f32 d = fp16_to_fp32(row_blocks[b].d);
            for (u32 l = 0; l < kQ8_0BlockSize; ++l) {
                sum += d * static_cast<f32>(row_blocks[b].qs[l]) *
                       x[b * kQ8_0BlockSize + l];
            }
        }
        y[r] = sum;
    }
}

void cpu_vec_dot_q4_k_ref(
    const BlockQ4_K* weight, const f32* x, f32* y, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ4_KBlockSize;
    for (u32 r = 0; r < rows; ++r) {
        f32 sum = 0.0f;
        const BlockQ4_K* row_blocks = weight + static_cast<u64>(r) * num_blocks;
        for (u32 b = 0; b < num_blocks; ++b) {
            const BlockQ4_K& blk = row_blocks[b];
            const f32 d = fp16_to_fp32(blk.d);
            const f32 dmin = fp16_to_fp32(blk.dmin);
            const f32* xb = x + static_cast<u64>(b) * kQ4_KBlockSize;

            for (int c = 0; c < 4; ++c) {
                u8 sc0 = 0, m0 = 0;
                u8 sc1 = 0, m1 = 0;
                get_scale_min_k4_ref(2 * c, blk.scales, sc0, m0);
                get_scale_min_k4_ref(2 * c + 1, blk.scales, sc1, m1);

                const f32 d0 = d * static_cast<f32>(sc0);
                const f32 min0 = dmin * static_cast<f32>(m0);
                const f32 d1 = d * static_cast<f32>(sc1);
                const f32 min1 = dmin * static_cast<f32>(m1);

                for (u32 l = 0; l < 32; ++l) {
                    const u8 q_byte = blk.qs[32 * c + l];
                    const f32 q0 = static_cast<f32>(q_byte & 0x0Fu);
                    const f32 q1 = static_cast<f32>((q_byte >> 4) & 0x0Fu);
                    sum += (d0 * q0 - min0) * xb[64 * c + l];
                    sum += (d1 * q1 - min1) * xb[64 * c + 32 + l];
                }
            }
        }
        y[r] = sum;
    }
}

void cpu_rmsnorm_f32_ref(
    const f32* x, const f32* weight, f32* out, u32 n, f32 eps) {
    f32 sum_sq = 0.0f;
    for (u32 i = 0; i < n; ++i) {
        sum_sq += x[i] * x[i];
    }
    const f32 inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<f32>(n) + eps);
    for (u32 i = 0; i < n; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void test_scheduler_cpu_fallback_and_cost_model() {
    HybridScheduler sched(nullptr);
    const PlacementDecision d_no_cuda =
        sched.decide_placement("gemv_q4_k", 4096, 8ULL * 1024ULL * 1024ULL, true);
    WININFER_CHECK(d_no_cuda.device == DeviceType::CPU);

    const u64 large_flops = 2ULL * 2048ULL * 2048ULL;
    const f64 cpu_ms = sched.estimate_cpu_ms("gemv_q4_k", large_flops);
    const f64 gpu_res_ms = sched.estimate_gpu_ms("gemv_q4_k", 1024ULL * 1024ULL, large_flops, true);
    WININFER_CHECK(gpu_res_ms < cpu_ms);

    const f64 gpu_nonres_ms =
        sched.estimate_gpu_ms("gemv_q4_k", 16ULL * 1024ULL * 1024ULL, large_flops, false);
    WININFER_CHECK(gpu_nonres_ms > gpu_res_ms);

    const f64 initial_cpu = sched.cpu_gflops();
    sched.record_cpu_measurement("gemv_q4_k", large_flops, 0.05);
    WININFER_CHECK(sched.cpu_gflops() != initial_cpu);

    const f64 initial_pcie = sched.pcie_bandwidth_gbps();
    sched.record_gpu_measurement(
        "gemv_q4_k", large_flops, 0.02, 8ULL * 1024ULL * 1024ULL, 1.0, 4096, 0.001);
    WININFER_CHECK(sched.pcie_bandwidth_gbps() != initial_pcie);
}

void test_cuda_unavailable_stubs() {
    CudaBackend backend;
    WININFER_CHECK(!backend.is_available());
    auto vram = backend.allocate_vram(1024);
    WININFER_CHECK(!vram.is_ok());
    auto pinned = backend.allocate_pinned(1024);
    WININFER_CHECK(!pinned.is_ok());
}

void verify_resident_f32(CudaBackend& backend, u32 rows, u32 cols) {
    std::vector<f32> h_w(static_cast<size_t>(rows) * cols);
    std::vector<f32> h_x(cols);
    std::vector<f32> h_y_ref(rows, 0.0f);
    std::vector<f32> h_y_gpu(rows, 0.0f);

    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = static_cast<f32>(static_cast<i32>(i % 29) - 14) * 0.03125f;
    }
    for (u32 c = 0; c < cols; ++c) {
        h_x[c] = static_cast<f32>(static_cast<i32>(c % 17) - 8) * 0.125f;
    }

    cpu_gemv_f32_ref(h_w.data(), h_x.data(), h_y_ref.data(), rows, cols);

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(f32));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(
        backend.gemv_resident_sync(d_w.value(), kGgmlTypeF32, h_x.data(), h_y_gpu.data(), rows, cols)
            .is_ok());

    for (u32 r = 0; r < rows; ++r) {
        WININFER_CHECK(std::fabs(h_y_gpu[r] - h_y_ref[r]) < 1e-3f);
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_resident_f16(CudaBackend& backend, u32 rows, u32 cols) {
    std::vector<u16> h_w(static_cast<size_t>(rows) * cols);
    std::vector<f32> h_x(cols);
    std::vector<f32> h_y_ref(rows, 0.0f);
    std::vector<f32> h_y_gpu(rows, 0.0f);

    for (size_t i = 0; i < h_w.size(); ++i) {
        const f32 v = static_cast<f32>(static_cast<i32>(i % 23) - 11) * 0.03125f;
        h_w[i] = fp32_to_fp16(v);
    }
    for (u32 c = 0; c < cols; ++c) {
        h_x[c] = static_cast<f32>(static_cast<i32>(c % 15) - 7) * 0.125f;
    }

    cpu_vec_dot_f16_ref(h_w.data(), h_x.data(), h_y_ref.data(), rows, cols);

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(u16));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(
        backend.gemv_resident_sync(d_w.value(), kGgmlTypeF16, h_x.data(), h_y_gpu.data(), rows, cols)
            .is_ok());

    for (u32 r = 0; r < rows; ++r) {
        WININFER_CHECK(std::fabs(h_y_gpu[r] - h_y_ref[r]) < 1e-3f);
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_resident_bf16(CudaBackend& backend, u32 rows, u32 cols) {
    std::vector<u16> h_w(static_cast<size_t>(rows) * cols);
    std::vector<f32> h_x(cols);
    std::vector<f32> h_y_ref(rows, 0.0f);
    std::vector<f32> h_y_gpu(rows, 0.0f);

    for (size_t i = 0; i < h_w.size(); ++i) {
        const f32 v = static_cast<f32>(static_cast<i32>(i % 21) - 10) * 0.0625f;
        h_w[i] = fp32_to_bf16(v);
    }
    for (u32 c = 0; c < cols; ++c) {
        h_x[c] = static_cast<f32>(static_cast<i32>(c % 19) - 9) * 0.125f;
    }

    cpu_vec_dot_bf16_ref(h_w.data(), h_x.data(), h_y_ref.data(), rows, cols);

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(u16));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(backend
                       .gemv_resident_sync(
                           d_w.value(), kGgmlTypeBF16, h_x.data(), h_y_gpu.data(), rows, cols)
                       .is_ok());

    f64 dot = 0.0;
    f64 norm_ref = 0.0;
    f64 norm_gpu = 0.0;
    f64 err_sq = 0.0;
    for (u32 r = 0; r < rows; ++r) {
        const f64 a = static_cast<f64>(h_y_ref[r]);
        const f64 b = static_cast<f64>(h_y_gpu[r]);
        dot += a * b;
        norm_ref += a * a;
        norm_gpu += b * b;
        const f64 diff = b - a;
        err_sq += diff * diff;
    }
    const f64 denom = std::sqrt(norm_ref * norm_gpu);
    if (denom > 1e-12) {
        const f64 cos_sim = dot / denom;
        const f64 rel_l2 = std::sqrt(err_sq / norm_ref);
        WININFER_CHECK(cos_sim > 0.9999);
        WININFER_CHECK(rel_l2 < 0.01);
    } else {
        for (u32 r = 0; r < rows; ++r) {
            WININFER_CHECK(std::fabs(h_y_gpu[r] - h_y_ref[r]) < 1e-2f);
        }
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_resident_q8_0(CudaBackend& backend, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ8_0BlockSize;
    std::vector<BlockQ8_0> h_w(static_cast<size_t>(rows) * num_blocks);
    std::vector<f32> h_x(cols);
    std::vector<f32> h_y_ref(rows, 0.0f);
    std::vector<f32> h_y_gpu(rows, 0.0f);

    for (size_t b = 0; b < h_w.size(); ++b) {
        h_w[b].d = fp32_to_fp16(0.05f + 0.01f * static_cast<f32>(b % 7));
        for (u32 l = 0; l < kQ8_0BlockSize; ++l) {
            h_w[b].qs[l] = static_cast<i8>(static_cast<i32>((b + l) % 31) - 15);
        }
    }
    for (u32 c = 0; c < cols; ++c) {
        h_x[c] = static_cast<f32>(static_cast<i32>(c % 13) - 6) * 0.25f;
    }

    cpu_vec_dot_q8_0_ref(h_w.data(), h_x.data(), h_y_ref.data(), rows, cols);

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(BlockQ8_0));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(backend
                       .gemv_resident_sync(
                           d_w.value(), kGgmlTypeQ8_0, h_x.data(), h_y_gpu.data(), rows, cols)
                       .is_ok());

    f64 dot = 0.0;
    f64 norm_ref = 0.0;
    f64 norm_gpu = 0.0;
    f64 err_sq = 0.0;
    for (u32 r = 0; r < rows; ++r) {
        const f64 a = static_cast<f64>(h_y_ref[r]);
        const f64 b = static_cast<f64>(h_y_gpu[r]);
        dot += a * b;
        norm_ref += a * a;
        norm_gpu += b * b;
        const f64 diff = b - a;
        err_sq += diff * diff;
    }
    const f64 denom = std::sqrt(norm_ref * norm_gpu);
    if (denom > 1e-12) {
        const f64 cos_sim = dot / denom;
        const f64 rel_l2 = std::sqrt(err_sq / norm_ref);
        WININFER_CHECK(cos_sim > 0.9999);
        WININFER_CHECK(rel_l2 < 0.01);
    } else {
        for (u32 r = 0; r < rows; ++r) {
            WININFER_CHECK(std::fabs(h_y_gpu[r] - h_y_ref[r]) < 1e-2f);
        }
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_resident_q4_0(CudaBackend& backend, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ4_0BlockSize;
    std::vector<BlockQ4_0> h_w(static_cast<size_t>(rows) * num_blocks);
    std::vector<f32> h_x(cols);
    std::vector<f32> h_y_ref(rows, 0.0f);
    std::vector<f32> h_y_gpu(rows, 0.0f);

    for (size_t b = 0; b < h_w.size(); ++b) {
        h_w[b].d = fp32_to_fp16(0.0625f + 0.01f * static_cast<f32>(b % 5));
        for (u32 j = 0; j < 16; ++j) {
            const u8 lo = static_cast<u8>((b + j) & 0x0Fu);
            const u8 hi = static_cast<u8>((b * 3 + j + 7) & 0x0Fu);
            h_w[b].qs[j] = static_cast<u8>(lo | (hi << 4));
        }
    }
    for (u32 c = 0; c < cols; ++c) {
        h_x[c] = static_cast<f32>(static_cast<i32>(c % 17) - 8) * 0.125f;
    }

    cpu_vec_dot_q4_0_ref(h_w.data(), h_x.data(), h_y_ref.data(), rows, cols);

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(BlockQ4_0));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(backend
                       .gemv_resident_sync(
                           d_w.value(), kGgmlTypeQ4_0, h_x.data(), h_y_gpu.data(), rows, cols)
                       .is_ok());

    for (u32 r = 0; r < rows; ++r) {
        WININFER_CHECK(std::fabs(h_y_gpu[r] - h_y_ref[r]) < 1e-2f);
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_batch_q8_0(CudaBackend& backend, u32 batch_m, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ8_0BlockSize;
    std::vector<BlockQ8_0> h_w(static_cast<size_t>(rows) * num_blocks);
    std::vector<f32> h_X(static_cast<size_t>(batch_m) * cols);
    std::vector<f32> h_Y_ref(static_cast<size_t>(batch_m) * rows, 0.0f);
    std::vector<f32> h_Y_gpu(static_cast<size_t>(batch_m) * rows, 0.0f);

    for (size_t b = 0; b < h_w.size(); ++b) {
        h_w[b].d = fp32_to_fp16(0.05f + 0.01f * static_cast<f32>(b % 7));
        for (u32 l = 0; l < kQ8_0BlockSize; ++l) {
            h_w[b].qs[l] = static_cast<i8>(static_cast<i32>((b + l) % 31) - 15);
        }
    }
    for (u32 m = 0; m < batch_m; ++m) {
        for (u32 c = 0; c < cols; ++c) {
            h_X[static_cast<size_t>(m) * cols + c] =
                static_cast<f32>(static_cast<i32>((c + m * 5) % 13) - 6) * 0.25f;
        }
        cpu_vec_dot_q8_0_ref(h_w.data(),
                             h_X.data() + static_cast<size_t>(m) * cols,
                             h_Y_ref.data() + static_cast<size_t>(m) * rows,
                             rows,
                             cols);
    }

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(BlockQ8_0));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(backend
                       .gemm_resident_batch_sync(d_w.value(),
                                                 kGgmlTypeQ8_0,
                                                 h_X.data(),
                                                 h_Y_gpu.data(),
                                                 batch_m,
                                                 rows,
                                                 cols)
                       .is_ok());

    for (u32 m = 0; m < batch_m; ++m) {
        f64 dot = 0.0;
        f64 norm_ref = 0.0;
        f64 norm_gpu = 0.0;
        f64 err_sq = 0.0;
        for (u32 r = 0; r < rows; ++r) {
            const size_t idx = static_cast<size_t>(m) * rows + r;
            const f64 a = static_cast<f64>(h_Y_ref[idx]);
            const f64 b = static_cast<f64>(h_Y_gpu[idx]);
            dot += a * b;
            norm_ref += a * a;
            norm_gpu += b * b;
            const f64 diff = b - a;
            err_sq += diff * diff;
        }
        const f64 denom = std::sqrt(norm_ref * norm_gpu);
        WININFER_CHECK(denom > 1e-12);
        const f64 cos_sim = dot / denom;
        const f64 rel_l2 = std::sqrt(err_sq / norm_ref);
        WININFER_CHECK(cos_sim > 0.9999);
        WININFER_CHECK(rel_l2 < 0.01);
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_batch_bf16(CudaBackend& backend, u32 batch_m, u32 rows, u32 cols) {
    std::vector<u16> h_w(static_cast<size_t>(rows) * cols);
    std::vector<f32> h_X(static_cast<size_t>(batch_m) * cols);
    std::vector<f32> h_Y_ref(static_cast<size_t>(batch_m) * rows, 0.0f);
    std::vector<f32> h_Y_gpu(static_cast<size_t>(batch_m) * rows, 0.0f);

    for (size_t i = 0; i < h_w.size(); ++i) {
        const f32 v = static_cast<f32>(static_cast<i32>(i % 21) - 10) * 0.0625f;
        h_w[i] = fp32_to_bf16(v);
    }
    for (u32 m = 0; m < batch_m; ++m) {
        for (u32 c = 0; c < cols; ++c) {
            h_X[static_cast<size_t>(m) * cols + c] =
                static_cast<f32>(static_cast<i32>((c + m * 3) % 19) - 9) * 0.125f;
        }
        cpu_vec_dot_bf16_ref(h_w.data(),
                             h_X.data() + static_cast<size_t>(m) * cols,
                             h_Y_ref.data() + static_cast<size_t>(m) * rows,
                             rows,
                             cols);
    }

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(u16));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(backend
                       .gemm_resident_batch_sync(d_w.value(),
                                                 kGgmlTypeBF16,
                                                 h_X.data(),
                                                 h_Y_gpu.data(),
                                                 batch_m,
                                                 rows,
                                                 cols)
                       .is_ok());

    for (u32 m = 0; m < batch_m; ++m) {
        f64 dot = 0.0;
        f64 norm_ref = 0.0;
        f64 norm_gpu = 0.0;
        f64 err_sq = 0.0;
        for (u32 r = 0; r < rows; ++r) {
            const size_t idx = static_cast<size_t>(m) * rows + r;
            const f64 a = static_cast<f64>(h_Y_ref[idx]);
            const f64 b = static_cast<f64>(h_Y_gpu[idx]);
            dot += a * b;
            norm_ref += a * a;
            norm_gpu += b * b;
            const f64 diff = b - a;
            err_sq += diff * diff;
        }
        const f64 denom = std::sqrt(norm_ref * norm_gpu);
        WININFER_CHECK(denom > 1e-12);
        const f64 cos_sim = dot / denom;
        const f64 rel_l2 = std::sqrt(err_sq / norm_ref);
        WININFER_CHECK(cos_sim > 0.9999);
        WININFER_CHECK(rel_l2 < 0.01);
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_batch_q4_0(CudaBackend& backend, u32 batch_m, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ4_0BlockSize;
    std::vector<BlockQ4_0> h_w(static_cast<size_t>(rows) * num_blocks);
    std::vector<f32> h_X(static_cast<size_t>(batch_m) * cols);
    std::vector<f32> h_Y_ref(static_cast<size_t>(batch_m) * rows, 0.0f);
    std::vector<f32> h_Y_gpu(static_cast<size_t>(batch_m) * rows, 0.0f);

    for (size_t b = 0; b < h_w.size(); ++b) {
        h_w[b].d = fp32_to_fp16(0.0625f + 0.01f * static_cast<f32>(b % 5));
        for (u32 j = 0; j < 16; ++j) {
            const u8 lo = static_cast<u8>((b + j) & 0x0Fu);
            const u8 hi = static_cast<u8>((b * 3 + j + 7) & 0x0Fu);
            h_w[b].qs[j] = static_cast<u8>(lo | (hi << 4));
        }
    }
    for (u32 m = 0; m < batch_m; ++m) {
        for (u32 c = 0; c < cols; ++c) {
            h_X[static_cast<size_t>(m) * cols + c] =
                static_cast<f32>(static_cast<i32>((c + m * 7) % 17) - 8) * 0.125f;
        }
        cpu_vec_dot_q4_0_ref(h_w.data(),
                             h_X.data() + static_cast<size_t>(m) * cols,
                             h_Y_ref.data() + static_cast<size_t>(m) * rows,
                             rows,
                             cols);
    }

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(BlockQ4_0));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(backend
                       .gemm_resident_batch_sync(d_w.value(),
                                                 kGgmlTypeQ4_0,
                                                 h_X.data(),
                                                 h_Y_gpu.data(),
                                                 batch_m,
                                                 rows,
                                                 cols)
                       .is_ok());

    for (u32 m = 0; m < batch_m; ++m) {
        f64 dot = 0.0;
        f64 norm_ref = 0.0;
        f64 norm_gpu = 0.0;
        f64 err_sq = 0.0;
        for (u32 r = 0; r < rows; ++r) {
            const size_t idx = static_cast<size_t>(m) * rows + r;
            const f64 a = static_cast<f64>(h_Y_ref[idx]);
            const f64 b = static_cast<f64>(h_Y_gpu[idx]);
            dot += a * b;
            norm_ref += a * a;
            norm_gpu += b * b;
            const f64 diff = b - a;
            err_sq += diff * diff;
        }
        const f64 denom = std::sqrt(norm_ref * norm_gpu);
        WININFER_CHECK(denom > 1e-12);
        const f64 cos_sim = dot / denom;
        const f64 rel_l2 = std::sqrt(err_sq / norm_ref);
        WININFER_CHECK(cos_sim > 0.9999);
        WININFER_CHECK(rel_l2 < 0.01);
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_resident_q4_k(CudaBackend& backend, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ4_KBlockSize;
    std::vector<BlockQ4_K> h_w(static_cast<size_t>(rows) * num_blocks);
    std::vector<f32> h_x(cols);
    std::vector<f32> h_y_ref(rows, 0.0f);
    std::vector<f32> h_y_gpu(rows, 0.0f);

    for (size_t b = 0; b < h_w.size(); ++b) {
        h_w[b].d = fp32_to_fp16(0.0625f);
        h_w[b].dmin = fp32_to_fp16(0.03125f);
        for (int i = 0; i < 12; ++i) {
            h_w[b].scales[i] = static_cast<u8>((b * 7 + i * 13) & 0xFFu);
        }
        for (u32 i = 0; i < kQ4_KBlockSize / 2; ++i) {
            const u8 lo = static_cast<u8>((b + i) & 0x0Fu);
            const u8 hi = static_cast<u8>((b * 3 + i + 5) & 0x0Fu);
            h_w[b].qs[i] = static_cast<u8>(lo | (hi << 4));
        }
    }
    for (u32 c = 0; c < cols; ++c) {
        h_x[c] = static_cast<f32>(static_cast<i32>(c % 19) - 9) * 0.125f;
    }

    cpu_vec_dot_q4_k_ref(h_w.data(), h_x.data(), h_y_ref.data(), rows, cols);

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(BlockQ4_K));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
    WININFER_CHECK(backend
                       .gemv_resident_sync(
                           d_w.value(), kGgmlTypeQ4_K, h_x.data(), h_y_gpu.data(), rows, cols)
                       .is_ok());

    for (u32 r = 0; r < rows; ++r) {
        WININFER_CHECK(std::fabs(h_y_gpu[r] - h_y_ref[r]) < 5e-2f);
    }
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void verify_batch_q4_k(CudaBackend& backend, u32 batch_m, u32 rows, u32 cols) {
    const u32 num_blocks = cols / kQ4_KBlockSize;
    std::vector<BlockQ4_K> h_w(static_cast<size_t>(rows) * num_blocks);
    std::vector<f32> h_X(static_cast<size_t>(batch_m) * cols);
    std::vector<f32> h_Y_ref(static_cast<size_t>(batch_m) * rows, 0.0f);
    std::vector<f32> h_Y_gpu(static_cast<size_t>(batch_m) * rows, 0.0f);

    for (size_t b = 0; b < h_w.size(); ++b) {
        h_w[b].d = fp32_to_fp16(0.0625f);
        h_w[b].dmin = fp32_to_fp16(0.03125f);
        for (int i = 0; i < 12; ++i) {
            h_w[b].scales[i] = static_cast<u8>((b * 7 + i * 13) & 0xFFu);
        }
        for (u32 i = 0; i < kQ4_KBlockSize / 2; ++i) {
            const u8 lo = static_cast<u8>((b + i) & 0x0Fu);
            const u8 hi = static_cast<u8>((b * 3 + i + 5) & 0x0Fu);
            h_w[b].qs[i] = static_cast<u8>(lo | (hi << 4));
        }
    }
    for (u32 m = 0; m < batch_m; ++m) {
        for (u32 c = 0; c < cols; ++c) {
            h_X[static_cast<size_t>(m) * cols + c] =
                static_cast<f32>(static_cast<i32>((c + m * 5) % 19) - 9) * 0.125f;
        }
    }

    auto d_w = backend.allocate_vram(h_w.size() * sizeof(BlockQ4_K));
    WININFER_CHECK(d_w.is_ok());
    WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());

    WININFER_CHECK(backend
                       .gemm_resident_batch_sync(d_w.value(),
                                                 kGgmlTypeQ4_K,
                                                 h_X.data(),
                                                 h_Y_gpu.data(),
                                                 batch_m,
                                                 rows,
                                                 cols)
                       .is_ok());

    for (u32 m = 0; m < batch_m; ++m) {
        WININFER_CHECK(backend
                           .gemv_resident_sync(d_w.value(),
                                               kGgmlTypeQ4_K,
                                               h_X.data() + static_cast<size_t>(m) * cols,
                                               h_Y_ref.data() + static_cast<size_t>(m) * rows,
                                               rows,
                                               cols)
                           .is_ok());
    }

    f32 max_abs = 0.0f;
    for (size_t i = 0; i < h_Y_gpu.size(); ++i) {
        const f32 diff = std::fabs(h_Y_gpu[i] - h_Y_ref[i]);
        if (diff > max_abs) {
            max_abs = diff;
        }
    }
    WININFER_CHECK(max_abs < 1e-3f);
    WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
}

void test_cuda_runtime_and_kernels() {
    CudaBackend backend;
    const Status init_st = backend.initialize(0, CudaBackend::kDefaultWddmVramCapBytes);
    if (!init_st.is_ok() || !backend.is_available()) {
        std::cout << "[SKIP] CUDA unavailable (" << init_st.message()
                  << "). Skipping GPU kernel tests.\n";
        return;
    }

    const CudaDeviceInfo& info = backend.device_info();
    std::cout << "[INFO] CUDA Device: " << info.name << " (SM " << info.compute_major << "."
              << info.compute_minor << ", VRAM " << (info.total_vram_bytes / (1024 * 1024))
              << " MiB, Budget " << (info.budget_vram_bytes / (1024 * 1024)) << " MiB)\n";
    WININFER_CHECK(info.total_vram_bytes > 0);
    WININFER_CHECK(info.budget_vram_bytes > 0);
    WININFER_CHECK(info.budget_vram_bytes <= CudaBackend::kDefaultWddmVramCapBytes);
    backend.shutdown();

    // 1. VRAM budget enforcement test (16 MiB cap)
    {
        constexpr u64 kTestCap = 16ULL * 1024ULL * 1024ULL;
        CudaBackend budgeted;
        WININFER_CHECK(budgeted.initialize(0, kTestCap).is_ok());

        auto a1 = budgeted.allocate_vram(4ULL * 1024ULL * 1024ULL);
        WININFER_CHECK(a1.is_ok());
        WININFER_CHECK(budgeted.vram_allocated_bytes() == 4ULL * 1024ULL * 1024ULL);

        auto a_fail = budgeted.allocate_vram(16ULL * 1024ULL * 1024ULL);
        WININFER_CHECK(!a_fail.is_ok());
        WININFER_CHECK(a_fail.status().code() == StatusCode::OutOfMemory);

        WININFER_CHECK(budgeted.free_vram(a1.value()).is_ok());
        WININFER_CHECK(budgeted.vram_allocated_bytes() == 0);
    }

    WININFER_CHECK(backend.initialize(0, CudaBackend::kDefaultWddmVramCapBytes).is_ok());

    // 2. Pinned memory + H2D/D2H round-trip
    {
        constexpr u64 kCount = 4096;
        constexpr u64 kBytes = kCount * sizeof(u32);
        auto h_src = backend.allocate_pinned(kBytes);
        auto h_dst = backend.allocate_pinned(kBytes);
        auto d_buf = backend.allocate_vram(kBytes);
        WININFER_CHECK(h_src.is_ok() && h_dst.is_ok() && d_buf.is_ok());

        auto* src_u32 = static_cast<u32*>(h_src.value().ptr);
        auto* dst_u32 = static_cast<u32*>(h_dst.value().ptr);
        for (u64 i = 0; i < kCount; ++i) {
            src_u32[i] = static_cast<u32>(i * 2654435761u + 17u);
            dst_u32[i] = 0u;
        }

        WININFER_CHECK(backend.copy_h2d_sync(d_buf.value().ptr, src_u32, kBytes).is_ok());
        WININFER_CHECK(backend.copy_d2h_sync(dst_u32, d_buf.value().ptr, kBytes).is_ok());
        WININFER_CHECK(std::memcmp(src_u32, dst_u32, static_cast<size_t>(kBytes)) == 0);

        WININFER_CHECK(backend.free_vram(d_buf.value()).is_ok());
        WININFER_CHECK(backend.free_pinned(h_src.value()).is_ok());
        WININFER_CHECK(backend.free_pinned(h_dst.value()).is_ok());
    }

    // 3. Resident GEMV equivalence across all types and both block (rows<=512) & warp (rows>512) regimes
    verify_resident_f32(backend, 64, 256);
    verify_resident_f32(backend, 640, 2048);

    verify_resident_f16(backend, 64, 256);
    verify_resident_f16(backend, 640, 2048);

    verify_resident_bf16(backend, 64, 2048);
    verify_resident_bf16(backend, 260, 8192);
    verify_resident_bf16(backend, 640, 2048);

    verify_resident_q4_0(backend, 64, 512);
    verify_resident_q4_0(backend, 640, 2048);

    verify_resident_q8_0(backend, 64, 2048);
    verify_resident_q8_0(backend, 640, 4096);
    verify_resident_q8_0(backend, 260, 8192);

    verify_resident_q4_k(backend, 32, 512);
    verify_resident_q4_k(backend, 640, 2048);

    // 3b. Batched multi-token resident GEMM (M = 2, 3, 4 on Q8_0, BF16, Q4_0)
    for (u32 batch_m : {2u, 3u, 4u}) {
        verify_batch_q8_0(backend, batch_m, 640, 2048);
        verify_batch_bf16(backend, batch_m, 640, 2048);
        verify_batch_q4_0(backend, batch_m, 640, 2048);
    }

    // 3b-large. Large-M prefill GEMM kernels (M = 26 tail, 64, 128 across cols=512..8192)
    for (u32 batch_m : {26u, 64u, 128u}) {
        verify_batch_q8_0(backend, batch_m, 516u, 2048u);
        verify_batch_q8_0(backend, batch_m, 260u, 8192u);
        verify_batch_bf16(backend, batch_m, 64u, 2048u);
        verify_batch_bf16(backend, batch_m, 260u, 8192u);
    }

    // 3c. Batched multi-token resident Q4_K GEMM (M = 8, 16) vs sequential gemv_resident_sync
    verify_batch_q4_k(backend, 8u, 640u, 2048u);
    verify_batch_q4_k(backend, 16u, 640u, 2048u);

    // 3d. hc_mix_fused_batch_sync (CUDA graph build + repeated hit) vs CPU reference
    {
        constexpr u32 kHc = 4u, kHs = 512u, kLr = 128u;
        constexpr u32 kHcDim = kHc * kHs;
        for (bool has_inject : {false, true}) {
            const u32 down_rows = has_inject ? (kLr + kHc) : kLr;
            const u32 d_nb = kHcDim / kQ8_0BlockSize;
            const u32 u_nb = kLr / kQ8_0BlockSize;
            std::vector<BlockQ8_0> h_down(static_cast<size_t>(down_rows) * d_nb);
            std::vector<BlockQ8_0> h_up(static_cast<size_t>(kHcDim) * u_nb);
            for (size_t b = 0; b < h_down.size(); ++b) {
                h_down[b].d = fp32_to_fp16(0.02f);
                for (u32 l = 0; l < kQ8_0BlockSize; ++l) h_down[b].qs[l] = static_cast<i8>(((b + l) % 15) - 7);
            }
            for (size_t b = 0; b < h_up.size(); ++b) {
                h_up[b].d = fp32_to_fp16(0.02f);
                for (u32 l = 0; l < kQ8_0BlockSize; ++l) h_up[b].qs[l] = static_cast<i8>(((b * 3 + l) % 13) - 6);
            }
            auto d_down = backend.allocate_vram(h_down.size() * sizeof(BlockQ8_0));
            auto d_up = backend.allocate_vram(h_up.size() * sizeof(BlockQ8_0));
            WININFER_CHECK(d_down.is_ok() && d_up.is_ok());
            WININFER_CHECK(backend.copy_h2d_sync(d_down.value().ptr, h_down.data(), d_down.value().bytes).is_ok());
            WININFER_CHECK(backend.copy_h2d_sync(d_up.value().ptr, h_up.data(), d_up.value().bytes).is_ok());
            for (u32 m : {2u, 3u, 4u, 64u}) {
                std::vector<f32> h_xn(static_cast<size_t>(m) * kHcDim);
                for (size_t i = 0; i < h_xn.size(); ++i) h_xn[i] = static_cast<f32>(static_cast<i32>(i % 17) - 8) * 0.1f;
                std::vector<f32> out_ref(static_cast<size_t>(m) * kHs, 0.0f);
                std::vector<f32> inj_ref(static_cast<size_t>(m) * kHc, 0.0f);
                const f32 inv_hc = 1.0f / static_cast<f32>(kHc);
                for (u32 t = 0; t < m; ++t) {
                    if (m > 4u && t != 0u && t != 17u && t != 63u) continue;
                    std::vector<f32> dn(down_rows, 0.0f), gt(kHcDim, 0.0f);
                    cpu_vec_dot_q8_0_ref(h_down.data(), h_xn.data() + static_cast<size_t>(t) * kHcDim, dn.data(), down_rows, kHcDim);
                    for (u32 i = 0; i < kLr; ++i) {
                        const f32 v = dn[i] * inv_hc;
                        dn[i] = v / (1.0f + std::exp(-v));
                    }
                    if (has_inject) {
                        for (u32 c = 0; c < kHc; ++c) inj_ref[static_cast<size_t>(t) * kHc + c] = dn[kLr + c];
                    }
                    cpu_vec_dot_q8_0_ref(h_up.data(), dn.data(), gt.data(), kHcDim, kLr);
                    for (u32 i = 0; i < kHs; ++i) {
                        f32 s = 0.0f;
                        for (u32 c = 0; c < kHc; ++c) {
                            const u32 off = c * kHs + i;
                            s += h_xn[static_cast<size_t>(t) * kHcDim + off] / (1.0f + std::exp(-gt[off]));
                        }
                        out_ref[static_cast<size_t>(t) * kHs + i] = s * inv_hc;
                    }
                }
                std::vector<f32> out_gpu(static_cast<size_t>(m) * kHs, 0.0f);
                std::vector<f32> inj_gpu(static_cast<size_t>(m) * kHc, 0.0f);
                // Run twice to exercise both graph capture/build and graph cache hit.
                for (int rep = 0; rep < 2; ++rep) {
                    WININFER_CHECK(backend.hc_mix_fused_batch_sync(
                        d_down.value(), kGgmlTypeQ8_0, d_up.value(), kGgmlTypeQ8_0,
                        has_inject, h_xn.data(), out_gpu.data(), has_inject ? inj_gpu.data() : nullptr,
                        m, kHc, kHs, kLr).is_ok());
                    f32 max_err = 0.0f;
                    for (u32 t = 0; t < m; ++t) {
                        if (m > 4u && t != 0u && t != 17u && t != 63u) continue;
                        for (u32 i = 0; i < kHs; ++i) {
                            const size_t idx = static_cast<size_t>(t) * kHs + i;
                            max_err = std::fmax(max_err, std::fabs(out_gpu[idx] - out_ref[idx]));
                        }
                    }
                    WININFER_CHECK(max_err < 5e-2f);
                    if (has_inject) {
                        f32 max_ierr = 0.0f;
                        for (u32 t = 0; t < m; ++t) {
                            if (m > 4u && t != 0u && t != 17u && t != 63u) continue;
                            for (u32 i = 0; i < kHc; ++i) {
                                const size_t idx = static_cast<size_t>(t) * kHc + i;
                                max_ierr = std::fmax(max_ierr, std::fabs(inj_gpu[idx] - inj_ref[idx]));
                            }
                        }
                        WININFER_CHECK(max_ierr < 5e-2f);
                    }
                }
            }
            WININFER_CHECK(backend.free_vram(d_down.value()).is_ok());
            WININFER_CHECK(backend.free_vram(d_up.value()).is_ok());
        }
    }

    // 3e. shared_expert_batch_async large-M (M = 64) vs CPU reference
    {
        constexpr u32 kM = 64u, kHs = 512u, kInter = 256u;
        const u32 nb_hs = kHs / kQ8_0BlockSize;
        const u32 nb_in = kInter / kQ8_0BlockSize;
        std::vector<BlockQ8_0> h_g(static_cast<size_t>(kInter) * nb_hs);
        std::vector<BlockQ8_0> h_u(static_cast<size_t>(kInter) * nb_hs);
        std::vector<BlockQ8_0> h_d(static_cast<size_t>(kHs) * nb_in);
        for (size_t b = 0; b < h_g.size(); ++b) {
            h_g[b].d = fp32_to_fp16(0.02f); h_u[b].d = fp32_to_fp16(0.02f);
            for (u32 l = 0; l < kQ8_0BlockSize; ++l) {
                h_g[b].qs[l] = static_cast<i8>(((b + l) % 15) - 7);
                h_u[b].qs[l] = static_cast<i8>(((b * 5 + l) % 13) - 6);
            }
        }
        for (size_t b = 0; b < h_d.size(); ++b) {
            h_d[b].d = fp32_to_fp16(0.02f);
            for (u32 l = 0; l < kQ8_0BlockSize; ++l) h_d[b].qs[l] = static_cast<i8>(((b + l * 3) % 11) - 5);
        }
        auto d_g = backend.allocate_vram(h_g.size() * sizeof(BlockQ8_0));
        auto d_u = backend.allocate_vram(h_u.size() * sizeof(BlockQ8_0));
        auto d_d = backend.allocate_vram(h_d.size() * sizeof(BlockQ8_0));
        WININFER_CHECK(d_g.is_ok() && d_u.is_ok() && d_d.is_ok());
        WININFER_CHECK(backend.copy_h2d_sync(d_g.value().ptr, h_g.data(), d_g.value().bytes).is_ok());
        WININFER_CHECK(backend.copy_h2d_sync(d_u.value().ptr, h_u.data(), d_u.value().bytes).is_ok());
        WININFER_CHECK(backend.copy_h2d_sync(d_d.value().ptr, h_d.data(), d_d.value().bytes).is_ok());
        std::vector<f32> h_x(static_cast<size_t>(kM) * kHs), out_gpu(static_cast<size_t>(kM) * kHs, 0.0f);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = static_cast<f32>(static_cast<i32>(i % 19) - 9) * 0.1f;
        WININFER_CHECK(backend.shared_expert_batch_async(
            d_g.value(), kGgmlTypeQ8_0, d_u.value(), kGgmlTypeQ8_0, d_d.value(), kGgmlTypeQ8_0,
            h_x.data(), kM, kHs, kInter).is_ok());
        WININFER_CHECK(backend.shared_expert_batch_finish(out_gpu.data(), kM, kHs).is_ok());
        for (u32 m : {0u, 17u, 63u}) {
            std::vector<f32> g(kInter), u(kInter), o(kHs);
            cpu_vec_dot_q8_0_ref(h_g.data(), h_x.data() + static_cast<size_t>(m) * kHs, g.data(), kInter, kHs);
            cpu_vec_dot_q8_0_ref(h_u.data(), h_x.data() + static_cast<size_t>(m) * kHs, u.data(), kInter, kHs);
            for (u32 i = 0; i < kInter; ++i) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            cpu_vec_dot_q8_0_ref(h_d.data(), g.data(), o.data(), kHs, kInter);
            f64 dot = 0.0, nr = 0.0, ng = 0.0;
            for (u32 i = 0; i < kHs; ++i) {
                const f64 a = o[i], b = out_gpu[static_cast<size_t>(m) * kHs + i];
                dot += a * b; nr += a * a; ng += b * b;
            }
            WININFER_CHECK(std::sqrt(nr * ng) > 1e-12);
            WININFER_CHECK(dot / std::sqrt(nr * ng) > 0.999);
        }
        WININFER_CHECK(backend.free_vram(d_g.value()).is_ok());
        WININFER_CHECK(backend.free_vram(d_u.value()).is_ok());
        WININFER_CHECK(backend.free_vram(d_d.value()).is_ok());
    }

    // 4. rmsnorm_f32 equivalence vs CPU scalar reference
    {
        constexpr u32 kN = 1024;
        constexpr f32 kEps = 1e-5f;
        std::vector<f32> h_x(kN);
        std::vector<f32> h_w(kN);
        std::vector<f32> h_out_ref(kN, 0.0f);
        std::vector<f32> h_out_gpu(kN, 0.0f);

        for (u32 i = 0; i < kN; ++i) {
            h_x[i] = static_cast<f32>(static_cast<i32>(i % 23) - 11) * 0.1f;
            h_w[i] = 0.5f + static_cast<f32>(i % 11) * 0.1f;
        }
        cpu_rmsnorm_f32_ref(h_x.data(), h_w.data(), h_out_ref.data(), kN, kEps);

        auto d_x = backend.allocate_vram(kN * sizeof(f32));
        auto d_w = backend.allocate_vram(kN * sizeof(f32));
        auto d_out = backend.allocate_vram(kN * sizeof(f32));
        WININFER_CHECK(d_x.is_ok() && d_w.is_ok() && d_out.is_ok());

        WININFER_CHECK(backend.copy_h2d_sync(d_x.value().ptr, h_x.data(), d_x.value().bytes).is_ok());
        WININFER_CHECK(backend.copy_h2d_sync(d_w.value().ptr, h_w.data(), d_w.value().bytes).is_ok());
        WININFER_CHECK(backend
                           .rmsnorm_f32(static_cast<const f32*>(d_x.value().ptr),
                                        static_cast<const f32*>(d_w.value().ptr),
                                        static_cast<f32*>(d_out.value().ptr),
                                        kN,
                                        kEps)
                           .is_ok());
        WININFER_CHECK(
            backend.copy_d2h_sync(h_out_gpu.data(), d_out.value().ptr, d_out.value().bytes).is_ok());

        for (u32 i = 0; i < kN; ++i) {
            WININFER_CHECK(std::fabs(h_out_gpu[i] - h_out_ref[i]) < 1e-4f);
        }

        WININFER_CHECK(backend.free_vram(d_x.value()).is_ok());
        WININFER_CHECK(backend.free_vram(d_w.value()).is_ok());
        WININFER_CHECK(backend.free_vram(d_out.value()).is_ok());
    }

    // 5. HybridScheduler with live CudaBackend
    {
        HybridScheduler sched(&backend);
        const PlacementDecision large_res =
            sched.decide_placement("gemv_f32", 0, 2ULL * 2048ULL * 2048ULL, true);
        WININFER_CHECK(large_res.device == DeviceType::CUDA);

        const PlacementDecision too_big_vram = sched.decide_placement(
            "gemv_f32", 0, 2ULL * 2048ULL * 2048ULL, false, 16ULL * 1024ULL * 1024ULL * 1024ULL);
        WININFER_CHECK(too_big_vram.device == DeviceType::CPU);
    }
}

}  // namespace

int main() {
    test_scheduler_cpu_fallback_and_cost_model();
    test_cuda_unavailable_stubs();
    test_cuda_runtime_and_kernels();
    std::cout << "test_cuda PASSED\n";
    return 0;
}
