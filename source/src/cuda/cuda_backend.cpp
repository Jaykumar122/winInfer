// Owner: Agent F (CUDA and Hybrid Scheduling)
// Optional CUDA Backend Implementation (GTX 1650 4 GB WDDM + CPU-only Stubs)

#include "wininfer/cuda/cuda_backend.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#ifdef WININFER_ENABLE_CUDA
namespace {
inline bool cuda_kick_c065_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("WININFER_DN_KICK_C065");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}
}  // namespace
#endif

#ifdef WININFER_ENABLE_CUDA
#include <cuda_runtime.h>
#if defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace wininfer::cuda::kernels {
cudaError_t launch_gemv_f32(const f32* weight,
                            const f32* x,
                            f32* y,
                            u32 rows,
                            u32 cols,
                            cudaStream_t stream);
cudaError_t launch_vec_dot_f16(const u16* weight,
                               const f32* x,
                               f32* y,
                               u32 rows,
                               u32 cols,
                               cudaStream_t stream);
cudaError_t launch_vec_dot_bf16(const u16* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream);
cudaError_t launch_vec_dot_q4_0(const BlockQ4_0* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream);
cudaError_t launch_gemm_batch_q8_0(const BlockQ8_0* weight,
                                   const f32* X,
                                   f32* Y,
                                   u32 batch_m,
                                   u32 rows,
                                   u32 cols,
                                   cudaStream_t stream);
cudaError_t launch_gemm_batch_q8_0_ex(const BlockQ8_0* weight,
                                      const f32* X,
                                      f32* Y,
                                      u32 batch_m,
                                      u32 rows,
                                      u32 cols,
                                      cudaStream_t stream,
                                      bool reuse_preq);
cudaError_t launch_gemm_batch_bf16(const u16* weight,
                                   const f32* X,
                                   f32* Y,
                                   u32 batch_m,
                                   u32 rows,
                                   u32 cols,
                                   cudaStream_t stream);
cudaError_t launch_gemm_batch_q4_0(const BlockQ4_0* weight,
                                   const f32* X,
                                   f32* Y,
                                   u32 batch_m,
                                   u32 rows,
                                   u32 cols,
                                   cudaStream_t stream);
cudaError_t launch_gemm_q4k_f32(const BlockQ4_K* weight,
                                const f32* X,
                                f32* Y,
                                u32 batch_m,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream);
cudaError_t launch_vec_dot_q8_0(const BlockQ8_0* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream);
cudaError_t launch_vec_dot_q4_k(const BlockQ4_K* weight,
                                const f32* x,
                                f32* y,
                                u32 rows,
                                u32 cols,
                                cudaStream_t stream);
cudaError_t launch_rmsnorm_f32(const f32* x,
                               const f32* weight,
                               f32* out,
                               u32 n,
                               f32 eps,
                               cudaStream_t stream);
cudaError_t launch_hc_silu_scale_inject(f32* down_buf,
                                        f32* inject_out,
                                        u32 lr,
                                        u32 hc,
                                        f32 inv_hc,
                                        bool has_inject,
                                        cudaStream_t stream);
cudaError_t launch_hc_gated_sum(const f32* xn,
                                const f32* gate,
                                f32* out,
                                u32 hs,
                                u32 hc,
                                f32 inv_hc,
                                cudaStream_t stream);
cudaError_t launch_add_broadcast_row(const f32* row_vec,
                                     f32* out_batch,
                                     u32 batch_m,
                                     u32 cols,
                                     cudaStream_t stream);
cudaError_t launch_hc_rmsnorm_batch(const f32* streams_batch,
                                    const f32* norm_w,
                                    f32* xn_batch,
                                    u32 batch_m,
                                    u32 hs,
                                    u32 hc,
                                    f32 eps,
                                    cudaStream_t stream);
cudaError_t launch_hc_silu_scale_inject_batch(const f32* down_batch,
                                              f32* lo_batch,
                                              f32* inject_batch,
                                              u32 batch_m,
                                              u32 down_rows,
                                              u32 lr,
                                              u32 hc,
                                              f32 inv_hc,
                                              bool has_inject,
                                              cudaStream_t stream);
cudaError_t launch_hc_gated_sum_batch(const f32* xn_batch,
                                      const f32* gate_batch,
                                      f32* out_batch,
                                      u32 batch_m,
                                      u32 hs,
                                      u32 hc,
                                      f32 inv_hc,
                                      cudaStream_t stream);
cudaError_t launch_swiglu_mul(const f32* gate,
                              const f32* up,
                              f32* out,
                              u32 n,
                              cudaStream_t stream);
cudaError_t launch_indexer_score_f32(const f32* Q_sum,
                                     const f32* K_idx,
                                     f32* S_out,
                                     u32 batch_m,
                                     u32 seq_len,
                                     u32 head_dim,
                                     cudaStream_t stream);
}  // namespace wininfer::cuda::kernels
#endif  // WININFER_ENABLE_CUDA

namespace wininfer::cuda {

#ifdef WININFER_ENABLE_CUDA
namespace {

Status cuda_status(cudaError_t err, const char* context) {
    if (err == cudaSuccess) {
        return Status::ok();
    }
    const StatusCode code =
        (err == cudaErrorMemoryAllocation) ? StatusCode::OutOfMemory : StatusCode::InternalError;
    return Status::error(code, std::string(context) + ": " + cudaGetErrorString(err));
}

u64 required_weight_bytes(u32 ggml_type_id, u32 rows, u32 cols) {
    const u64 elements = static_cast<u64>(rows) * static_cast<u64>(cols);
    switch (ggml_type_id) {
        case kGgmlTypeF32:
            return elements * sizeof(f32);
        case kGgmlTypeF16:
        case kGgmlTypeBF16:
            return elements * sizeof(u16);
        case kGgmlTypeQ4_0:
            return (elements / kQ4_0BlockSize) * sizeof(BlockQ4_0);
        case kGgmlTypeQ8_0:
            return (elements / kQ8_0BlockSize) * sizeof(BlockQ8_0);
        case kGgmlTypeQ4_K:
            return (elements / kQ4_KBlockSize) * sizeof(BlockQ4_K);
        default:
            return 0;
    }
}

}  // namespace
#endif  // WININFER_ENABLE_CUDA

CudaBackend::~CudaBackend() {
    shutdown();
}

Status CudaBackend::initialize(int device_id, u64 vram_budget_cap_bytes) {
#ifdef WININFER_ENABLE_CUDA
    std::lock_guard<std::mutex> lock(mutex_);
    if (available_) {
        return Status::ok();
    }

    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count <= 0) {
        return Status::error(
            StatusCode::NotImplemented,
            err != cudaSuccess ? std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err)
                               : "No CUDA-capable devices found");
    }

    if (device_id < 0 || device_id >= device_count) {
        return Status::error(StatusCode::InvalidArgument, "Invalid CUDA device ID");
    }

    err = cudaSetDevice(device_id);
    if (err != cudaSuccess) {
        return cuda_status(err, "cudaSetDevice");
    }

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        return cuda_status(err, "cudaGetDeviceProperties");
    }

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err != cudaSuccess) {
        return cuda_status(err, "cudaMemGetInfo");
    }

    cudaStream_t stream = nullptr;
    err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        return cuda_status(err, "cudaStreamCreateWithFlags");
    }

    // Preallocate reusable scratch buffers (~1.06 MiB VRAM + pinned host)
    constexpr u64 kScratchXBytes = static_cast<u64>(kScratchMaxXFloats) * sizeof(f32);
    constexpr u64 kScratchYBytes = static_cast<u64>(kScratchMaxYFloats) * sizeof(f32);

    void* dx = nullptr;
    void* dy = nullptr;
    void* hx = nullptr;
    void* hy = nullptr;

    auto cleanup_scratch = [&]() {
        if (dx != nullptr) cudaFree(dx);
        if (dy != nullptr) cudaFree(dy);
        if (hx != nullptr) cudaFreeHost(hx);
        if (hy != nullptr) cudaFreeHost(hy);
        cudaStreamDestroy(stream);
    };

    if ((err = cudaMalloc(&dx, static_cast<size_t>(kScratchXBytes))) != cudaSuccess ||
        (err = cudaMalloc(&dy, static_cast<size_t>(kScratchYBytes))) != cudaSuccess ||
        (err = cudaMallocHost(&hx, static_cast<size_t>(kScratchXBytes))) != cudaSuccess ||
        (err = cudaMallocHost(&hy, static_cast<size_t>(kScratchYBytes))) != cudaSuccess) {
        cleanup_scratch();
        return cuda_status(err, "Preallocate resident GEMV scratch buffers");
    }

    // Refresh free VRAM after scratch allocation, then reserve WDDM safety margin
    cudaMemGetInfo(&free_bytes, &total_bytes);
    const u64 free_u64 = static_cast<u64>(free_bytes);
    const u64 safe_free =
        (free_u64 > kWddmSafetyReserveBytes) ? (free_u64 - kWddmSafetyReserveBytes) : 0ULL;

    device_info_ = CudaDeviceInfo{};
    device_info_.device_id = device_id;
    device_info_.name = prop.name;
    device_info_.compute_major = prop.major;
    device_info_.compute_minor = prop.minor;
    device_info_.total_vram_bytes = static_cast<u64>(total_bytes);
    device_info_.free_vram_bytes = free_u64;
    device_info_.budget_vram_bytes = std::min<u64>(vram_budget_cap_bytes, safe_free);
    device_info_.multi_processor_count = prop.multiProcessorCount;
    device_info_.shared_mem_per_block = static_cast<u64>(prop.sharedMemPerBlock);
    device_info_.warp_size = prop.warpSize;

    stream_ = static_cast<void*>(stream);
    cudaEvent_t sync_ev = nullptr;
    if (cudaEventCreateWithFlags(&sync_ev, cudaEventDisableTiming) == cudaSuccess) {
        sync_event_ = static_cast<void*>(sync_ev);
    }
    cudaEvent_t sh_ev = nullptr;
    if (cudaEventCreateWithFlags(&sh_ev, cudaEventDisableTiming) == cudaSuccess) {
        shared_event_ = static_cast<void*>(sh_ev);
    }
    d_x_scratch_ = VramAllocation{dx, kScratchXBytes};
    d_y_scratch_ = VramAllocation{dy, kScratchYBytes};
    h_pinned_x_ = PinnedAllocation{hx, kScratchXBytes};
    h_pinned_y_ = PinnedAllocation{hy, kScratchYBytes};
    vram_allocated_bytes_.store(0, std::memory_order_release);
    available_ = true;
    return Status::ok();
#else
    (void)device_id;
    (void)vram_budget_cap_bytes;
    available_ = false;
    return Status::error(StatusCode::NotImplemented,
                         "CUDA backend disabled (WININFER_ENABLE_CUDA not defined)");
#endif
}

void CudaBackend::shutdown() {
#ifdef WININFER_ENABLE_CUDA
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& e : shared_batch_graphs_) {
        if (e.exec != nullptr) {
            cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(e.exec));
            e.exec = nullptr;
        }
    }
    shared_batch_graphs_.clear();
    for (auto& e : hc_batch_graphs_) {
        if (e.exec != nullptr) {
            cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(e.exec));
            e.exec = nullptr;
        }
    }
    hc_batch_graphs_.clear();
    if (sync_event_ != nullptr) {
        cudaEventDestroy(static_cast<cudaEvent_t>(sync_event_));
        sync_event_ = nullptr;
    }
    if (shared_event_ != nullptr) {
        cudaEventDestroy(static_cast<cudaEvent_t>(shared_event_));
        shared_event_ = nullptr;
    }
    if (stream_ != nullptr) {
        cudaStream_t stream = static_cast<cudaStream_t>(stream_);
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
        stream_ = nullptr;
    }
    if (d_x_scratch_.ptr != nullptr) {
        cudaFree(d_x_scratch_.ptr);
        d_x_scratch_ = VramAllocation{};
    }
    if (d_y_scratch_.ptr != nullptr) {
        cudaFree(d_y_scratch_.ptr);
        d_y_scratch_ = VramAllocation{};
    }
    if (d_hc_xn_scratch_.ptr != nullptr) {
        cudaFree(d_hc_xn_scratch_.ptr);
        d_hc_xn_scratch_ = VramAllocation{};
    }
    if (d_idx_q_.ptr != nullptr) {
        cudaFree(d_idx_q_.ptr);
        d_idx_q_ = VramAllocation{};
    }
    if (d_idx_k_.ptr != nullptr) {
        cudaFree(d_idx_k_.ptr);
        d_idx_k_ = VramAllocation{};
    }
    if (d_idx_s_.ptr != nullptr) {
        cudaFree(d_idx_s_.ptr);
        d_idx_s_ = VramAllocation{};
    }
    if (h_pinned_x_.ptr != nullptr) {
        cudaFreeHost(h_pinned_x_.ptr);
        h_pinned_x_ = PinnedAllocation{};
    }
    if (h_pinned_y_.ptr != nullptr) {
        cudaFreeHost(h_pinned_y_.ptr);
        h_pinned_y_ = PinnedAllocation{};
    }
    available_ = false;
    device_info_ = CudaDeviceInfo{};
    vram_allocated_bytes_.store(0, std::memory_order_release);
#else
    available_ = false;
    stream_ = nullptr;
#endif
}

Status CudaBackend::refresh_vram_info() {
#ifdef WININFER_ENABLE_CUDA
    std::lock_guard<std::mutex> lock(mutex_);
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    const cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err != cudaSuccess) {
        return cuda_status(err, "cudaMemGetInfo");
    }
    device_info_.free_vram_bytes = static_cast<u64>(free_bytes);
    device_info_.total_vram_bytes = static_cast<u64>(total_bytes);
    return Status::ok();
#else
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

u64 CudaBackend::query_free_vram_bytes() const noexcept {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return 0u;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return 0u;
    }
    return static_cast<u64>(free_bytes);
#else
    return 0u;
#endif
}

u64 CudaBackend::vram_remaining_budget_bytes() const noexcept {
    const u64 allocated = vram_allocated_bytes_.load(std::memory_order_acquire);
    if (allocated >= device_info_.budget_vram_bytes) {
        return 0;
    }
    return device_info_.budget_vram_bytes - allocated;
}

bool CudaBackend::can_allocate_vram(u64 bytes) const noexcept {
    if (!available_ || bytes == 0) {
        return false;
    }
    return bytes <= vram_remaining_budget_bytes();
}

Result<VramAllocation> CudaBackend::allocate_vram(u64 bytes) {
#ifdef WININFER_ENABLE_CUDA
    if (bytes == 0) {
        return Status::error(StatusCode::InvalidArgument, "VRAM allocation size must be > 0");
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }

    const u64 current = vram_allocated_bytes_.load(std::memory_order_acquire);
    u64 next_total = 0;
    if (!checked_add_u64(current, bytes, next_total) ||
        next_total > device_info_.budget_vram_bytes) {
        return Status::error(StatusCode::OutOfMemory,
                             "VRAM allocation exceeds strict WDDM VRAM budget");
    }

    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, static_cast<size_t>(bytes));
    if (err != cudaSuccess || ptr == nullptr) {
        return cuda_status(err, "cudaMalloc");
    }

    vram_allocated_bytes_.store(next_total, std::memory_order_release);
    return VramAllocation{ptr, bytes};
#else
    (void)bytes;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::free_vram(VramAllocation& alloc) {
#ifdef WININFER_ENABLE_CUDA
    if (alloc.ptr == nullptr) {
        alloc.bytes = 0;
        return Status::ok();
    }

    std::lock_guard<std::mutex> lock(mutex_);
    // Invalidate any cached graphs referencing this VRAM block before freeing.
    if (stream_ != nullptr) {
        bool need_sync = false;
        for (const auto& e : hc_batch_graphs_) {
            if (e.down == alloc.ptr || e.up == alloc.ptr) { need_sync = true; break; }
        }
        if (!need_sync) {
            for (const auto& e : shared_batch_graphs_) {
                if (e.gate == alloc.ptr || e.up == alloc.ptr || e.down == alloc.ptr) { need_sync = true; break; }
            }
        }
        if (need_sync) {
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
            for (auto it = hc_batch_graphs_.begin(); it != hc_batch_graphs_.end(); ) {
                if (it->down == alloc.ptr || it->up == alloc.ptr) {
                    if (it->exec != nullptr) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(it->exec));
                    it = hc_batch_graphs_.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = shared_batch_graphs_.begin(); it != shared_batch_graphs_.end(); ) {
                if (it->gate == alloc.ptr || it->up == alloc.ptr || it->down == alloc.ptr) {
                    if (it->exec != nullptr) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(it->exec));
                    it = shared_batch_graphs_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    const cudaError_t err = cudaFree(alloc.ptr);
    const u64 current = vram_allocated_bytes_.load(std::memory_order_acquire);
    const u64 updated = (current >= alloc.bytes) ? (current - alloc.bytes) : 0;
    vram_allocated_bytes_.store(updated, std::memory_order_release);

    alloc.ptr = nullptr;
    alloc.bytes = 0;
    return cuda_status(err, "cudaFree");
#else
    (void)alloc;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Result<PinnedAllocation> CudaBackend::allocate_pinned(u64 bytes) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (bytes == 0) {
        return Status::error(StatusCode::InvalidArgument, "Pinned allocation size must be > 0");
    }

    void* ptr = nullptr;
    const cudaError_t err = cudaMallocHost(&ptr, static_cast<size_t>(bytes));
    if (err != cudaSuccess || ptr == nullptr) {
        return cuda_status(err, "cudaMallocHost");
    }
    return PinnedAllocation{ptr, bytes};
#else
    (void)bytes;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::free_pinned(PinnedAllocation& alloc) {
#ifdef WININFER_ENABLE_CUDA
    if (alloc.ptr == nullptr) {
        alloc.bytes = 0;
        return Status::ok();
    }
    const cudaError_t err = cudaFreeHost(alloc.ptr);
    alloc.ptr = nullptr;
    alloc.bytes = 0;
    return cuda_status(err, "cudaFreeHost");
#else
    (void)alloc;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::copy_h2d_async(void* dst_device, const void* src_host, u64 bytes) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (bytes == 0) {
        return Status::ok();
    }
    if (dst_device == nullptr || src_host == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null pointer in copy_h2d_async");
    }
    const cudaError_t err = cudaMemcpyAsync(dst_device,
                                            src_host,
                                            static_cast<size_t>(bytes),
                                            cudaMemcpyHostToDevice,
                                            static_cast<cudaStream_t>(stream_));
    if (err == cudaSuccess) {
        pcie_h2d_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    return cuda_status(err, "cudaMemcpyAsync H2D");
#else
    (void)dst_device;
    (void)src_host;
    (void)bytes;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::copy_d2h_async(void* dst_host, const void* src_device, u64 bytes) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (bytes == 0) {
        return Status::ok();
    }
    if (dst_host == nullptr || src_device == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null pointer in copy_d2h_async");
    }
    const cudaError_t err = cudaMemcpyAsync(dst_host,
                                            src_device,
                                            static_cast<size_t>(bytes),
                                            cudaMemcpyDeviceToHost,
                                            static_cast<cudaStream_t>(stream_));
    if (err == cudaSuccess) {
        pcie_d2h_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    return cuda_status(err, "cudaMemcpyAsync D2H");
#else
    (void)dst_host;
    (void)src_device;
    (void)bytes;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::copy_h2d_sync(void* dst_device, const void* src_host, u64 bytes) {
    Status st = copy_h2d_async(dst_device, src_host, bytes);
    if (!st.is_ok()) {
        return st;
    }
    return synchronize();
}

Status CudaBackend::copy_d2h_sync(void* dst_host, const void* src_device, u64 bytes) {
    Status st = copy_d2h_async(dst_host, src_device, bytes);
    if (!st.is_ok()) {
        return st;
    }
    return synchronize();
}

Status CudaBackend::synchronize() {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);
    if (sync_event_ != nullptr) {
        cudaEvent_t ev = static_cast<cudaEvent_t>(sync_event_);
        cudaError_t err = cudaEventRecord(ev, stream);
        if (err != cudaSuccess) {
            return cuda_status(err, "cudaEventRecord");
        }
        // Low-latency spin-poll avoids Windows WDDM thread-sleep wake-up jitter on short GEMVs.
        for (int spin = 0; spin < 65536; ++spin) {
            err = cudaEventQuery(ev);
            if (err == cudaSuccess) {
                return Status::ok();
            }
            if (err != cudaErrorNotReady) {
                return cuda_status(err, "cudaEventQuery");
            }
#if defined(_MSC_VER)
            _mm_pause();
#endif
        }
    }
    const cudaError_t err = cudaStreamSynchronize(stream);
    return cuda_status(err, "cudaStreamSynchronize");
#else
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::gemv_f32(
    const f32* d_weight_rm, const f32* d_x, f32* d_y, u32 rows, u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (d_weight_rm == nullptr || d_x == nullptr || d_y == nullptr || rows == 0 || cols == 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for gemv_f32");
    }
    const cudaError_t err = kernels::launch_gemv_f32(
        d_weight_rm, d_x, d_y, rows, cols, static_cast<cudaStream_t>(stream_));
    return cuda_status(err, "launch_gemv_f32");
#else
    (void)d_weight_rm;
    (void)d_x;
    (void)d_y;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::vec_dot_f16(
    const u16* d_weight_f16, const f32* d_x, f32* d_y, u32 rows, u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (d_weight_f16 == nullptr || d_x == nullptr || d_y == nullptr || rows == 0 || cols == 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for vec_dot_f16");
    }
    const cudaError_t err = kernels::launch_vec_dot_f16(
        d_weight_f16, d_x, d_y, rows, cols, static_cast<cudaStream_t>(stream_));
    return cuda_status(err, "launch_vec_dot_f16");
#else
    (void)d_weight_f16;
    (void)d_x;
    (void)d_y;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::vec_dot_bf16(
    const u16* d_weight_bf16, const f32* d_x, f32* d_y, u32 rows, u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (d_weight_bf16 == nullptr || d_x == nullptr || d_y == nullptr || rows == 0 || cols == 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for vec_dot_bf16");
    }
    const cudaError_t err = kernels::launch_vec_dot_bf16(
        d_weight_bf16, d_x, d_y, rows, cols, static_cast<cudaStream_t>(stream_));
    return cuda_status(err, "launch_vec_dot_bf16");
#else
    (void)d_weight_bf16;
    (void)d_x;
    (void)d_y;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::vec_dot_q4_0(
    const BlockQ4_0* d_weight_q4_0, const f32* d_x, f32* d_y, u32 rows, u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (d_weight_q4_0 == nullptr || d_x == nullptr || d_y == nullptr || rows == 0 || cols == 0 ||
        (cols % kQ4_0BlockSize) != 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for vec_dot_q4_0");
    }
    const cudaError_t err = kernels::launch_vec_dot_q4_0(
        d_weight_q4_0, d_x, d_y, rows, cols, static_cast<cudaStream_t>(stream_));
    return cuda_status(err, "launch_vec_dot_q4_0");
#else
    (void)d_weight_q4_0;
    (void)d_x;
    (void)d_y;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::vec_dot_q8_0(
    const BlockQ8_0* d_weight_q8, const f32* d_x, f32* d_y, u32 rows, u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (d_weight_q8 == nullptr || d_x == nullptr || d_y == nullptr || rows == 0 || cols == 0 ||
        (cols % kQ8_0BlockSize) != 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for vec_dot_q8_0");
    }
    const cudaError_t err = kernels::launch_vec_dot_q8_0(
        d_weight_q8, d_x, d_y, rows, cols, static_cast<cudaStream_t>(stream_));
    return cuda_status(err, "launch_vec_dot_q8_0");
#else
    (void)d_weight_q8;
    (void)d_x;
    (void)d_y;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::vec_dot_q4_k(
    const BlockQ4_K* d_weight_q4k, const f32* d_x, f32* d_y, u32 rows, u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (d_weight_q4k == nullptr || d_x == nullptr || d_y == nullptr || rows == 0 || cols == 0 ||
        (cols % kQ4_KBlockSize) != 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for vec_dot_q4_k");
    }
    const cudaError_t err = kernels::launch_vec_dot_q4_k(
        d_weight_q4k, d_x, d_y, rows, cols, static_cast<cudaStream_t>(stream_));
    return cuda_status(err, "launch_vec_dot_q4_k");
#else
    (void)d_weight_q4k;
    (void)d_x;
    (void)d_y;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::rmsnorm_f32(
    const f32* d_x, const f32* d_weight, f32* d_out, u32 n, f32 eps) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (d_x == nullptr || d_weight == nullptr || d_out == nullptr || n == 0 || eps <= 0.0f) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for rmsnorm_f32");
    }
    const cudaError_t err = kernels::launch_rmsnorm_f32(
        d_x, d_weight, d_out, n, eps, static_cast<cudaStream_t>(stream_));
    return cuda_status(err, "launch_rmsnorm_f32");
#else
    (void)d_x;
    (void)d_weight;
    (void)d_out;
    (void)n;
    (void)eps;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::dispatch_resident_kernel(
    const VramAllocation& weight_vram, u32 ggml_type_id, u32 rows, u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    const f32* d_x = static_cast<const f32*>(d_x_scratch_.ptr);
    f32* d_y = static_cast<f32*>(d_y_scratch_.ptr);

    switch (ggml_type_id) {
        case kGgmlTypeF32:
            return gemv_f32(static_cast<const f32*>(weight_vram.ptr), d_x, d_y, rows, cols);
        case kGgmlTypeF16:
            return vec_dot_f16(static_cast<const u16*>(weight_vram.ptr), d_x, d_y, rows, cols);
        case kGgmlTypeBF16:
            return vec_dot_bf16(static_cast<const u16*>(weight_vram.ptr), d_x, d_y, rows, cols);
        case kGgmlTypeQ4_0:
            return vec_dot_q4_0(
                static_cast<const BlockQ4_0*>(weight_vram.ptr), d_x, d_y, rows, cols);
        case kGgmlTypeQ8_0:
            return vec_dot_q8_0(
                static_cast<const BlockQ8_0*>(weight_vram.ptr), d_x, d_y, rows, cols);
        case kGgmlTypeQ4_K:
            return vec_dot_q4_k(
                static_cast<const BlockQ4_K*>(weight_vram.ptr), d_x, d_y, rows, cols);
        default:
            return Status::error(StatusCode::UnsupportedFormat,
                                 "Unsupported ggml_type_id for resident GEMV");
    }
#else
    (void)weight_vram;
    (void)ggml_type_id;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::gemv_resident_async(const VramAllocation& weight_vram,
                                        u32 ggml_type_id,
                                        const f32* host_x,
                                        u32 rows,
                                        u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!weight_vram.valid() || host_x == nullptr || rows == 0 || cols == 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "Invalid arguments for gemv_resident_async");
    }
    if (rows > kScratchMaxYFloats || cols > kScratchMaxXFloats) {
        return Status::error(StatusCode::BoundsError,
                             "gemv_resident_async dimensions exceed preallocated scratch");
    }
    const u64 req_bytes = required_weight_bytes(ggml_type_id, rows, cols);
    if (req_bytes == 0) {
        return Status::error(StatusCode::UnsupportedFormat,
                             "Unsupported ggml_type_id for gemv_resident_async");
    }
    if (weight_vram.bytes < req_bytes) {
        return Status::error(StatusCode::BoundsError,
                             "weight_vram allocation smaller than required tensor size");
    }

    const u64 x_bytes = static_cast<u64>(cols) * sizeof(f32);
    const u64 y_bytes = static_cast<u64>(rows) * sizeof(f32);
    std::memcpy(h_pinned_x_.ptr, host_x, static_cast<size_t>(x_bytes));

    Status st = copy_h2d_async(d_x_scratch_.ptr, h_pinned_x_.ptr, x_bytes);
    if (!st.is_ok()) {
        return st;
    }
    st = dispatch_resident_kernel(weight_vram, ggml_type_id, rows, cols);
    if (!st.is_ok()) {
        return st;
    }
    Status st_d2h = copy_d2h_async(h_pinned_y_.ptr, d_y_scratch_.ptr, y_bytes);
    if (st_d2h.is_ok() && cuda_kick_c065_enabled()) {
        (void)cudaStreamQuery(static_cast<cudaStream_t>(stream_));
    }
    return st_d2h;
#else
    (void)weight_vram;
    (void)ggml_type_id;
    (void)host_x;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::gemv_resident_finish(f32* host_y, u32 rows) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (host_y == nullptr || rows == 0 || rows > kScratchMaxYFloats) {
        return Status::error(StatusCode::InvalidArgument,
                             "Invalid arguments for gemv_resident_finish");
    }
    const Status st = synchronize();
    if (!st.is_ok()) {
        return st;
    }
    std::memcpy(host_y, h_pinned_y_.ptr, static_cast<size_t>(rows) * sizeof(f32));
    return Status::ok();
#else
    (void)host_y;
    (void)rows;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::gemv_resident_sync(const VramAllocation& weight_vram,
                                       u32 ggml_type_id,
                                       const f32* host_x,
                                       f32* host_y,
                                       u32 rows,
                                       u32 cols) {
    Status st = gemv_resident_async(weight_vram, ggml_type_id, host_x, rows, cols);
    if (!st.is_ok()) {
        return st;
    }
    return gemv_resident_finish(host_y, rows);
}

Status CudaBackend::gemm_resident_batch_sync(const VramAllocation& weight_vram,
                                             u32 ggml_type_id,
                                             const f32* host_X_flat,
                                             f32* host_Y_flat,
                                             u32 batch_m,
                                             u32 rows,
                                             u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!weight_vram.valid() || host_X_flat == nullptr || host_Y_flat == nullptr || batch_m == 0 ||
        rows == 0 || cols == 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "Invalid arguments for gemm_resident_batch_sync");
    }
    if (batch_m == 1) {
        return gemv_resident_sync(weight_vram, ggml_type_id, host_X_flat, host_Y_flat, rows, cols);
    }

    const u64 req_bytes = required_weight_bytes(ggml_type_id, rows, cols);
    if (req_bytes == 0) {
        return Status::error(StatusCode::UnsupportedFormat,
                             "Unsupported ggml_type_id for gemm_resident_batch_sync");
    }
    if (weight_vram.bytes < req_bytes) {
        return Status::error(StatusCode::BoundsError,
                             "weight_vram allocation smaller than required tensor size");
    }

    const u64 total_x_floats = static_cast<u64>(batch_m) * static_cast<u64>(cols);
    const u64 total_y_floats = static_cast<u64>(batch_m) * static_cast<u64>(rows);
    const bool fast_q4_k = (ggml_type_id == kGgmlTypeQ4_K && (cols % kQ4_KBlockSize) == 0);
    const bool fast_type = (ggml_type_id == kGgmlTypeQ8_0 && (cols % kQ8_0BlockSize) == 0) ||
                           (ggml_type_id == kGgmlTypeBF16) ||
                           (ggml_type_id == kGgmlTypeQ4_0 && (cols % kQ4_0BlockSize) == 0) ||
                           fast_q4_k;

    if (fast_type && total_x_floats <= kScratchMaxXFloats && total_y_floats <= kScratchMaxYFloats) {
        // Keep legacy warp kernels (which declare f32 acc[8]) bounded to M<=8 when large-M paths don't apply.
        u32 chunk_cap = kMaxBatchGemmM;
        if (fast_q4_k) {
            chunk_cap = batch_m;
        } else if (ggml_type_id == kGgmlTypeQ4_0) {
            chunk_cap = 8u;
        } else if (ggml_type_id == kGgmlTypeQ8_0 && cols > 8192u) {
            chunk_cap = 8u;
        } else if (ggml_type_id == kGgmlTypeBF16 && (cols & 31u) != 0u) {
            chunk_cap = 8u;
        }
        cudaStream_t stream = static_cast<cudaStream_t>(stream_);

        // Campaign 012: Single H2D, back-to-back async launches across M-chunks, single D2H + sync.
        // Eliminates 3/4 of cudaStreamSynchronize() roundtrips for Q8_0/BF16/Q4_0 when batch_m=32.
        const u64 all_x_bytes = total_x_floats * sizeof(f32);
        const u64 all_y_bytes = total_y_floats * sizeof(f32);
        std::memcpy(h_pinned_x_.ptr, host_X_flat, static_cast<size_t>(all_x_bytes));

        Status st = copy_h2d_async(d_x_scratch_.ptr, h_pinned_x_.ptr, all_x_bytes);
        if (!st.is_ok()) {
            return st;
        }

        const f32* d_X_base = static_cast<const f32*>(d_x_scratch_.ptr);
        f32* d_Y_base = static_cast<f32*>(d_y_scratch_.ptr);

        for (u32 m0 = 0; m0 < batch_m; m0 += chunk_cap) {
            const u32 cur_m = (batch_m - m0 < chunk_cap) ? (batch_m - m0) : chunk_cap;
            const f32* d_X = d_X_base + static_cast<u64>(m0) * cols;
            f32* d_Y = d_Y_base + static_cast<u64>(m0) * rows;
            cudaError_t err = cudaSuccess;

            switch (ggml_type_id) {
                case kGgmlTypeQ8_0:
                    err = kernels::launch_gemm_batch_q8_0(
                        static_cast<const BlockQ8_0*>(weight_vram.ptr),
                        d_X,
                        d_Y,
                        cur_m,
                        rows,
                        cols,
                        stream);
                    break;
                case kGgmlTypeBF16:
                    err = kernels::launch_gemm_batch_bf16(
                        static_cast<const u16*>(weight_vram.ptr), d_X, d_Y, cur_m, rows, cols, stream);
                    break;
                case kGgmlTypeQ4_0:
                    err = kernels::launch_gemm_batch_q4_0(
                        static_cast<const BlockQ4_0*>(weight_vram.ptr),
                        d_X,
                        d_Y,
                        cur_m,
                        rows,
                        cols,
                        stream);
                    break;
                case kGgmlTypeQ4_K:
                    err = kernels::launch_gemm_q4k_f32(
                        static_cast<const BlockQ4_K*>(weight_vram.ptr),
                        d_X,
                        d_Y,
                        cur_m,
                        rows,
                        cols,
                        stream);
                    break;
                default:
                    return Status::error(StatusCode::UnsupportedFormat, "Unsupported batch type");
            }
            st = cuda_status(err, "launch_gemm_batch");
            if (!st.is_ok()) {
                return st;
            }
        }

        st = copy_d2h_async(h_pinned_y_.ptr, d_y_scratch_.ptr, all_y_bytes);
        if (!st.is_ok()) {
            return st;
        }
        if (cuda_kick_c065_enabled()) {
            (void)cudaStreamQuery(stream);
        }
        st = synchronize();
        if (!st.is_ok()) {
            return st;
        }
        std::memcpy(host_Y_flat, h_pinned_y_.ptr, static_cast<size_t>(all_y_bytes));
        return Status::ok();
    }

    // Fallback: loop of single-token gemv_resident_sync
    for (u32 m = 0; m < batch_m; ++m) {
        const Status st = gemv_resident_sync(weight_vram,
                                             ggml_type_id,
                                             host_X_flat + static_cast<u64>(m) * cols,
                                             host_Y_flat + static_cast<u64>(m) * rows,
                                             rows,
                                             cols);
        if (!st.is_ok()) {
            return st;
        }
    }
    return Status::ok();
#else
    (void)weight_vram;
    (void)ggml_type_id;
    (void)host_X_flat;
    (void)host_Y_flat;
    (void)batch_m;
    (void)rows;
    (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::gemm_qkv_resident_batch_async(const VramAllocation& q_vram, u32 q_type, u32 q_rows,
                                                  const VramAllocation& k_vram, u32 k_type, u32 k_rows,
                                                  const VramAllocation& v_vram, u32 v_type, u32 v_rows,
                                                  const f32* host_X_flat,
                                                  u32 batch_m,
                                                  u32 cols) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!q_vram.valid() || !k_vram.valid() || !v_vram.valid() ||
        !host_X_flat || batch_m == 0u || batch_m > kMaxBatchGemmM ||
        q_rows == 0u || k_rows == 0u || v_rows == 0u || cols == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for gemm_qkv_resident_batch_async");
    }
    auto align4 = [](u64 n) -> u64 { return (n + 3ULL) & ~3ULL; };
    const u64 x_floats = static_cast<u64>(batch_m) * cols;
    const u64 q_floats = static_cast<u64>(batch_m) * q_rows;
    const u64 k_floats = static_cast<u64>(batch_m) * k_rows;
    const u64 v_floats = static_cast<u64>(batch_m) * v_rows;
    const u64 off_k = align4(q_floats);
    const u64 off_v = off_k + align4(k_floats);
    const u64 y_floats = off_v + v_floats;
    if (x_floats > kScratchMaxXFloats || y_floats > kScratchMaxYFloats) {
        return Status::error(StatusCode::BoundsError, "gemm_qkv_resident_batch_async exceeds scratch buffers");
    }
    const u64 x_bytes = x_floats * sizeof(f32);
    const u64 y_bytes = y_floats * sizeof(f32);
    std::memcpy(h_pinned_x_.ptr, host_X_flat, static_cast<size_t>(x_bytes));

    cudaStream_t stream = static_cast<cudaStream_t>(stream_);
    const f32* d_x = static_cast<const f32*>(d_x_scratch_.ptr);
    f32* d_y = static_cast<f32*>(d_y_scratch_.ptr);
    f32* d_q = d_y;
    f32* d_k = d_y + off_k;
    f32* d_v = d_y + off_v;

    bool q8_preq_ready = false;
    auto launch_one = [&](const VramAllocation& w, u32 tid, f32* out_ptr, u32 r) -> cudaError_t {
        if (batch_m == 1u) {
            switch (tid) {
                case kGgmlTypeQ8_0: return kernels::launch_vec_dot_q8_0(static_cast<const BlockQ8_0*>(w.ptr), d_x, out_ptr, r, cols, stream);
                case kGgmlTypeBF16: return kernels::launch_vec_dot_bf16(static_cast<const u16*>(w.ptr), d_x, out_ptr, r, cols, stream);
                case kGgmlTypeQ4_0: return kernels::launch_vec_dot_q4_0(static_cast<const BlockQ4_0*>(w.ptr), d_x, out_ptr, r, cols, stream);
                default: return cudaErrorInvalidValue;
            }
        }
        switch (tid) {
            case kGgmlTypeQ8_0: {
                const bool reuse = q8_preq_ready;
                q8_preq_ready = true;
                return kernels::launch_gemm_batch_q8_0_ex(
                    static_cast<const BlockQ8_0*>(w.ptr), d_x, out_ptr, batch_m, r, cols, stream, reuse);
            }
            case kGgmlTypeBF16: return kernels::launch_gemm_batch_bf16(static_cast<const u16*>(w.ptr), d_x, out_ptr, batch_m, r, cols, stream);
            case kGgmlTypeQ4_0: return kernels::launch_gemm_batch_q4_0(static_cast<const BlockQ4_0*>(w.ptr), d_x, out_ptr, batch_m, r, cols, stream);
            default: return cudaErrorInvalidValue;
        }
    };

    Status st = copy_h2d_async(d_x_scratch_.ptr, h_pinned_x_.ptr, x_bytes);
    if (!st.is_ok()) return st;
    if (!(st = cuda_status(launch_one(q_vram, q_type, d_q, q_rows), "qkv_q")).is_ok()) return st;
    if (!(st = cuda_status(launch_one(k_vram, k_type, d_k, k_rows), "qkv_k")).is_ok()) return st;
    if (!(st = cuda_status(launch_one(v_vram, v_type, d_v, v_rows), "qkv_v")).is_ok()) return st;
    if (!(st = copy_d2h_async(h_pinned_y_.ptr, d_y_scratch_.ptr, y_bytes)).is_ok()) return st;
    if (cuda_kick_c065_enabled()) {
        (void)cudaStreamQuery(stream);
    }
    return Status::ok();
#else
    (void)q_vram; (void)q_type; (void)q_rows; (void)k_vram; (void)k_type; (void)k_rows;
    (void)v_vram; (void)v_type; (void)v_rows; (void)host_X_flat; (void)batch_m; (void)cols;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::gemm_qkv_resident_batch_finish(f32* host_q_out, u32 q_rows,
                                                   f32* host_k_out, u32 k_rows,
                                                   f32* host_v_out, u32 v_rows,
                                                   u32 batch_m) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!host_q_out || !host_k_out || !host_v_out || batch_m == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for gemm_qkv_resident_batch_finish");
    }
    auto align4 = [](u64 n) -> u64 { return (n + 3ULL) & ~3ULL; };
    const u64 q_floats = static_cast<u64>(batch_m) * q_rows;
    const u64 k_floats = static_cast<u64>(batch_m) * k_rows;
    const u64 v_floats = static_cast<u64>(batch_m) * v_rows;
    const u64 off_k = align4(q_floats);
    const u64 off_v = off_k + align4(k_floats);
    if (off_v + v_floats > kScratchMaxYFloats) {
        return Status::error(StatusCode::BoundsError, "gemm_qkv_resident_batch_finish exceeds scratch buffers");
    }
    Status st = synchronize();
    if (!st.is_ok()) return st;
    const f32* hy = static_cast<const f32*>(h_pinned_y_.ptr);
    std::memcpy(host_q_out, hy, static_cast<size_t>(q_floats * sizeof(f32)));
    std::memcpy(host_k_out, hy + off_k, static_cast<size_t>(k_floats * sizeof(f32)));
    std::memcpy(host_v_out, hy + off_v, static_cast<size_t>(v_floats * sizeof(f32)));
    return Status::ok();
#else
    (void)host_q_out; (void)q_rows; (void)host_k_out; (void)k_rows; (void)host_v_out; (void)v_rows; (void)batch_m;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::gemm_qkv_resident_batch_sync(const VramAllocation& q_vram, u32 q_type, u32 q_rows,
                                                 const VramAllocation& k_vram, u32 k_type, u32 k_rows,
                                                 const VramAllocation& v_vram, u32 v_type, u32 v_rows,
                                                 const f32* host_X_flat,
                                                 f32* host_q_out,
                                                 f32* host_k_out,
                                                 f32* host_v_out,
                                                 u32 batch_m,
                                                 u32 cols) {
    Status st = gemm_qkv_resident_batch_async(q_vram, q_type, q_rows,
                                              k_vram, k_type, k_rows,
                                              v_vram, v_type, v_rows,
                                              host_X_flat, batch_m, cols);
    if (!st.is_ok()) return st;
    return gemm_qkv_resident_batch_finish(host_q_out, q_rows,
                                          host_k_out, k_rows,
                                          host_v_out, v_rows,
                                          batch_m);
}

Status CudaBackend::gemm_eh_pair_sync(const VramAllocation& we_vram,
                                      const VramAllocation& wh_vram,
                                      u32 q_type,
                                      const f32* host_e_norm,
                                      const f32* host_h_norm_batch,
                                      f32* host_out_batch,
                                      u32 batch_m,
                                      u32 hc,
                                      u32 hs) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!we_vram.valid() || !wh_vram.valid() || q_type != kGgmlTypeQ8_0 ||
        !host_e_norm || !host_h_norm_batch || !host_out_batch ||
        batch_m == 0u || hc == 0u || hs == 0u) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for gemm_eh_pair_sync");
    }
    const u32 h_rows = batch_m * hc;
    if (h_rows > kMaxBatchGemmM) {
        return Status::error(StatusCode::BoundsError, "gemm_eh_pair_sync exceeds kMaxBatchGemmM");
    }
    const u64 e_floats = static_cast<u64>(batch_m) * hs;
    const u64 h_floats = static_cast<u64>(h_rows) * hs;
    if (e_floats + h_floats > kScratchMaxXFloats || h_floats + e_floats > kScratchMaxYFloats) {
        return Status::error(StatusCode::BoundsError, "gemm_eh_pair_sync exceeds scratch buffers");
    }
    f32* hx = static_cast<f32*>(h_pinned_x_.ptr);
    std::memcpy(hx, host_e_norm, static_cast<size_t>(e_floats * sizeof(f32)));
    std::memcpy(hx + e_floats, host_h_norm_batch, static_cast<size_t>(h_floats * sizeof(f32)));
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);
    const f32* d_e = static_cast<const f32*>(d_x_scratch_.ptr);
    const f32* d_h = d_e + e_floats;
    f32* d_out = static_cast<f32*>(d_y_scratch_.ptr);
    f32* d_eo = d_out + h_floats;

    Status st = copy_h2d_async(d_x_scratch_.ptr, hx, (e_floats + h_floats) * sizeof(f32));
    if (!st.is_ok()) return st;
    if (batch_m == 1u) {
        st = cuda_status(kernels::launch_vec_dot_q8_0(
            static_cast<const BlockQ8_0*>(we_vram.ptr), d_e, d_eo, hs, hs, stream), "eh_we");
    } else {
        st = cuda_status(kernels::launch_gemm_batch_q8_0(
            static_cast<const BlockQ8_0*>(we_vram.ptr), d_e, d_eo, batch_m, hs, hs, stream), "eh_we");
    }
    if (!st.is_ok()) return st;
    if (h_rows == 1u) {
        st = cuda_status(kernels::launch_vec_dot_q8_0(
            static_cast<const BlockQ8_0*>(wh_vram.ptr), d_h, d_out, hs, hs, stream), "eh_wh");
    } else {
        st = cuda_status(kernels::launch_gemm_batch_q8_0(
            static_cast<const BlockQ8_0*>(wh_vram.ptr), d_h, d_out, h_rows, hs, hs, stream), "eh_wh");
    }
    if (!st.is_ok()) return st;
    if (batch_m == 1u) {
        st = cuda_status(kernels::launch_add_broadcast_row(d_eo, d_out, hc, hs, stream), "eh_add");
        if (!st.is_ok()) return st;
    } else {
        for (u32 m = 0u; m < batch_m; ++m) {
            st = cuda_status(kernels::launch_add_broadcast_row(
                d_eo + static_cast<size_t>(m) * hs,
                d_out + static_cast<size_t>(m) * hc * hs,
                hc, hs, stream), "eh_add");
            if (!st.is_ok()) return st;
        }
    }
    if (!(st = copy_d2h_async(h_pinned_y_.ptr, d_out, h_floats * sizeof(f32))).is_ok()) return st;
    if (cuda_kick_c065_enabled()) {
        (void)cudaStreamQuery(stream);
    }
    if (!(st = synchronize()).is_ok()) return st;
    std::memcpy(host_out_batch, h_pinned_y_.ptr, static_cast<size_t>(h_floats * sizeof(f32)));
    return Status::ok();
#else
    (void)we_vram; (void)wh_vram; (void)q_type; (void)host_e_norm; (void)host_h_norm_batch;
    (void)host_out_batch; (void)batch_m; (void)hc; (void)hs;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::hc_mix_fused_sync(const VramAllocation& down_vram,
                                      u32 down_type_id,
                                      const VramAllocation& up_vram,
                                      u32 up_type_id,
                                      bool has_inject,
                                      const f32* host_xn,
                                      f32* host_layer_in,
                                      f32* host_inject,
                                      u32 hc,
                                      u32 hs,
                                      u32 lr) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!down_vram.valid() || !up_vram.valid() || !host_xn || !host_layer_in || hc == 0 || hs == 0 || lr == 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for hc_mix_fused_sync");
    }
    const u32 hc_dim = hc * hs;
    const u32 down_rows = has_inject ? (lr + hc) : lr;
    const u64 need_y = static_cast<u64>(hs) + hc + down_rows + hc_dim;
    if (hc_dim > kScratchMaxXFloats || need_y > kScratchMaxYFloats) {
        return Status::error(StatusCode::BoundsError, "hc_mix_fused_sync exceeds scratch buffers");
    }

    const u64 x_bytes = static_cast<u64>(hc_dim) * sizeof(f32);
    std::memcpy(h_pinned_x_.ptr, host_xn, static_cast<size_t>(x_bytes));
    Status st = copy_h2d_async(d_x_scratch_.ptr, h_pinned_x_.ptr, x_bytes);
    if (!st.is_ok()) return st;

    f32* d_xn = static_cast<f32*>(d_x_scratch_.ptr);
    f32* d_out = static_cast<f32*>(d_y_scratch_.ptr);
    f32* d_inj = d_out + hs;
    f32* d_down = d_inj + hc;
    f32* d_gate = d_down + down_rows;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);

    auto launch_mv = [&](const VramAllocation& w, u32 tid, const f32* x_ptr, f32* y_ptr, u32 r, u32 c) -> cudaError_t {
        switch (tid) {
            case kGgmlTypeF32:  return kernels::launch_gemv_f32(static_cast<const f32*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeF16:  return kernels::launch_vec_dot_f16(static_cast<const u16*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeBF16: return kernels::launch_vec_dot_bf16(static_cast<const u16*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeQ4_0: return kernels::launch_vec_dot_q4_0(static_cast<const BlockQ4_0*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeQ8_0: return kernels::launch_vec_dot_q8_0(static_cast<const BlockQ8_0*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeQ4_K: return kernels::launch_vec_dot_q4_k(static_cast<const BlockQ4_K*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            default: return cudaErrorInvalidValue;
        }
    };

    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    st = cuda_status(launch_mv(down_vram, down_type_id, d_xn, d_down, down_rows, hc_dim), "hc_down");
    if (!st.is_ok()) return st;
    st = cuda_status(kernels::launch_hc_silu_scale_inject(d_down, d_inj, lr, hc, inv_hc, has_inject, stream), "hc_silu");
    if (!st.is_ok()) return st;
    st = cuda_status(launch_mv(up_vram, up_type_id, d_down, d_gate, hc_dim, lr), "hc_up");
    if (!st.is_ok()) return st;
    st = cuda_status(kernels::launch_hc_gated_sum(d_xn, d_gate, d_out, hs, hc, inv_hc, stream), "hc_sum");
    if (!st.is_ok()) return st;

    const u64 out_floats = has_inject ? (static_cast<u64>(hs) + hc) : static_cast<u64>(hs);
    const u64 out_bytes = out_floats * sizeof(f32);
    st = copy_d2h_async(h_pinned_y_.ptr, d_out, out_bytes);
    if (!st.is_ok()) return st;
    st = synchronize();
    if (!st.is_ok()) return st;

    const f32* hy = static_cast<const f32*>(h_pinned_y_.ptr);
    std::memcpy(host_layer_in, hy, static_cast<size_t>(hs) * sizeof(f32));
    if (has_inject && host_inject != nullptr) {
        std::memcpy(host_inject, hy + hs, static_cast<size_t>(hc) * sizeof(f32));
    }
    return Status::ok();
#else
    (void)down_vram; (void)down_type_id; (void)up_vram; (void)up_type_id;
    (void)has_inject; (void)host_xn; (void)host_layer_in; (void)host_inject;
    (void)hc; (void)hs; (void)lr;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::hc_mix_fused_batch_sync(const VramAllocation& down_vram,
                                            u32 down_type_id,
                                            const VramAllocation& up_vram,
                                            u32 up_type_id,
                                            bool has_inject,
                                            const f32* host_xn_batch,
                                            f32* host_layer_in_batch,
                                            f32* host_inject_batch,
                                            u32 batch_m,
                                            u32 hc,
                                            u32 hs,
                                            u32 lr,
                                            const VramAllocation* norm_vram,
                                            f32 rms_norm_eps) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!down_vram.valid() || !up_vram.valid() || !host_xn_batch || !host_layer_in_batch ||
        batch_m == 0 || batch_m > 256u || hc == 0 || hs == 0 || lr == 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for hc_mix_fused_batch_sync");
    }
    const bool gpu_norm = (norm_vram != nullptr && norm_vram->valid());
    if (batch_m == 1u && !gpu_norm) {
        return hc_mix_fused_sync(down_vram, down_type_id, up_vram, up_type_id,
                                 has_inject, host_xn_batch, host_layer_in_batch, host_inject_batch,
                                 hc, hs, lr);
    }
    const u32 hc_dim = hc * hs;
    const u32 down_rows = has_inject ? (lr + hc) : lr;
    auto align4 = [](u64 n) -> u64 { return (n + 3ULL) & ~3ULL; };
    const u64 total_x = static_cast<u64>(batch_m) * hc_dim;
    const u64 total_out = static_cast<u64>(batch_m) * hs;
    const u64 total_inj = has_inject ? static_cast<u64>(batch_m) * hc : 0ULL;
    const u64 total_down = static_cast<u64>(batch_m) * down_rows;
    const u64 total_lo = static_cast<u64>(batch_m) * lr;
    const u64 total_gate = static_cast<u64>(batch_m) * hc_dim;
    const u64 off_inj = align4(total_out);
    const u64 off_down = off_inj + align4(total_inj);
    const u64 off_lo = off_down + align4(total_down);
    const u64 off_gate = off_lo + align4(total_lo);
    const u64 off_xn = off_gate + align4(total_gate);
    const bool use_ext_xn = gpu_norm && (off_xn + align4(total_x) > kScratchMaxYFloats);
    const u64 need_y = (gpu_norm && !use_ext_xn) ? (off_xn + align4(total_x)) : off_xn;
    if (total_x > kScratchMaxXFloats || need_y > kScratchMaxYFloats) {
        return Status::error(StatusCode::BoundsError, "hc_mix_fused_batch_sync exceeds scratch buffers");
    }
    if (use_ext_xn && (!d_hc_xn_scratch_.valid() || d_hc_xn_scratch_.bytes < total_x * sizeof(f32))) {
        const u64 need_xn_bytes = static_cast<u64>(kScratchMaxXFloats) * sizeof(f32);
        void* p = nullptr;
        if (cudaMalloc(&p, static_cast<size_t>(need_xn_bytes)) != cudaSuccess) {
            return Status::error(StatusCode::OutOfMemory, "Failed to allocate d_hc_xn_scratch_");
        }
        if (d_hc_xn_scratch_.ptr != nullptr) {
            cudaFree(d_hc_xn_scratch_.ptr);
        }
        d_hc_xn_scratch_ = VramAllocation{p, need_xn_bytes};
    }

    const u64 x_bytes = total_x * sizeof(f32);
    std::memcpy(h_pinned_x_.ptr, host_xn_batch, static_cast<size_t>(x_bytes));

    const f32* d_in_base = static_cast<const f32*>(d_x_scratch_.ptr);
    f32* d_out_base = static_cast<f32*>(d_y_scratch_.ptr);
    f32* d_inj_base = d_out_base + off_inj;
    f32* d_down_all = d_out_base + off_down;
    f32* d_lo_all = d_out_base + off_lo;
    f32* d_gate_all = d_out_base + off_gate;
    f32* d_xn_buf = gpu_norm ? (use_ext_xn ? static_cast<f32*>(d_hc_xn_scratch_.ptr) : (d_out_base + off_xn)) : nullptr;
    const f32* d_xn_base = gpu_norm ? d_xn_buf : d_in_base;
    const void* norm_ptr = gpu_norm ? norm_vram->ptr : nullptr;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);

    auto launch_gemm = [&](const VramAllocation& w, u32 tid, const f32* x_ptr, f32* y_ptr, u32 r, u32 c) -> cudaError_t {
        switch (tid) {
            case kGgmlTypeQ8_0: return kernels::launch_gemm_batch_q8_0(static_cast<const BlockQ8_0*>(w.ptr), x_ptr, y_ptr, batch_m, r, c, stream);
            case kGgmlTypeBF16: return kernels::launch_gemm_batch_bf16(static_cast<const u16*>(w.ptr), x_ptr, y_ptr, batch_m, r, c, stream);
            case kGgmlTypeQ4_0: return kernels::launch_gemm_batch_q4_0(static_cast<const BlockQ4_0*>(w.ptr), x_ptr, y_ptr, batch_m, r, c, stream);
            default: {
                for (u32 m = 0; m < batch_m; ++m) {
                    const f32* xm = x_ptr + static_cast<size_t>(m) * c;
                    f32* ym = y_ptr + static_cast<size_t>(m) * r;
                    cudaError_t err = cudaErrorInvalidValue;
                    switch (tid) {
                        case kGgmlTypeF32:  err = kernels::launch_gemv_f32(static_cast<const f32*>(w.ptr), xm, ym, r, c, stream); break;
                        case kGgmlTypeF16:  err = kernels::launch_vec_dot_f16(static_cast<const u16*>(w.ptr), xm, ym, r, c, stream); break;
                        case kGgmlTypeQ4_K: err = kernels::launch_vec_dot_q4_k(static_cast<const BlockQ4_K*>(w.ptr), xm, ym, r, c, stream); break;
                        default: break;
                    }
                    if (err != cudaSuccess) return err;
                }
                return cudaSuccess;
            }
        }
    };

    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    const u64 out_floats = off_inj + total_inj;
    const u64 out_bytes = out_floats * sizeof(f32);

    auto enqueue_body = [&]() -> bool {
        if (cudaMemcpyAsync(d_x_scratch_.ptr, h_pinned_x_.ptr, static_cast<size_t>(x_bytes),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }
        if (gpu_norm) {
            if (kernels::launch_hc_rmsnorm_batch(
                    d_in_base, static_cast<const f32*>(norm_ptr), d_xn_buf,
                    batch_m, hs, hc, rms_norm_eps, stream) != cudaSuccess) {
                return false;
            }
        }
        if (launch_gemm(down_vram, down_type_id, d_xn_base, d_down_all, down_rows, hc_dim) != cudaSuccess) {
            return false;
        }
        if (kernels::launch_hc_silu_scale_inject_batch(
                d_down_all, d_lo_all, has_inject ? d_inj_base : d_lo_all,
                batch_m, down_rows, lr, hc, inv_hc, has_inject, stream) != cudaSuccess) {
            return false;
        }
        if (launch_gemm(up_vram, up_type_id, d_lo_all, d_gate_all, hc_dim, lr) != cudaSuccess) {
            return false;
        }
        if (kernels::launch_hc_gated_sum_batch(
                d_xn_base, d_gate_all, d_out_base, batch_m, hs, hc, inv_hc, stream) != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(h_pinned_y_.ptr, d_out_base, static_cast<size_t>(out_bytes),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
        return true;
    };

    static const bool hc_graph_disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_HC_GRAPH_C071");
        return v != nullptr && v[0] == '1';
    }();
    bool launched_graph = false;
    if (!hc_graph_disabled && batch_m <= 4u) {
        void* g_exec = nullptr;
        for (const auto& e : hc_batch_graphs_) {
            if (e.down == down_vram.ptr && e.up == up_vram.ptr && e.norm == norm_ptr &&
                e.down_type == down_type_id && e.up_type == up_type_id &&
                e.hs == hs && e.hc == hc && e.lr == lr &&
                e.batch_m == batch_m && e.has_inject == has_inject) {
                g_exec = e.exec;
                break;
            }
        }
        if (g_exec == nullptr) {
            if (hc_batch_graphs_.size() >= 512u) {
                for (auto& e : hc_batch_graphs_) {
                    if (e.exec != nullptr) {
                        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(e.exec));
                    }
                }
                hc_batch_graphs_.clear();
            }
            if (!enqueue_body()) {
                return cuda_status(cudaGetLastError(), "hc_batch_warmup");
            }
            (void)cudaStreamSynchronize(stream);
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                const bool cap_ok = enqueue_body();
                const cudaError_t cap_err = cudaStreamEndCapture(stream, &graph);
                if (cap_err == cudaSuccess && cap_ok && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                        g_exec = exec;
                        HcGraphEntry entry{};
                        entry.down = down_vram.ptr;
                        entry.up = up_vram.ptr;
                        entry.norm = norm_ptr;
                        entry.down_type = down_type_id;
                        entry.up_type = up_type_id;
                        entry.hs = hs;
                        entry.hc = hc;
                        entry.lr = lr;
                        entry.batch_m = batch_m;
                        entry.has_inject = has_inject;
                        entry.exec = exec;
                        hc_batch_graphs_.push_back(entry);
                    }
                    cudaGraphDestroy(graph);
                } else {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void)cudaGetLastError();
                }
            }
        }
        if (g_exec != nullptr) {
            if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_exec), stream) != cudaSuccess) {
                return cuda_status(cudaGetLastError(), "hc_batch_graph_launch");
            }
            pcie_h2d_bytes_.fetch_add(x_bytes, std::memory_order_relaxed);
            pcie_d2h_bytes_.fetch_add(out_bytes, std::memory_order_relaxed);
            launched_graph = true;
        }
    }

    if (!launched_graph) {
        if (!enqueue_body()) {
            return cuda_status(cudaGetLastError(), "hc_batch_enqueue");
        }
        pcie_h2d_bytes_.fetch_add(x_bytes, std::memory_order_relaxed);
        pcie_d2h_bytes_.fetch_add(out_bytes, std::memory_order_relaxed);
    }
    if (cuda_kick_c065_enabled()) {
        (void)cudaStreamQuery(stream);
    }
    Status st = synchronize();
    if (!st.is_ok()) return st;

    const f32* hy = static_cast<const f32*>(h_pinned_y_.ptr);
    std::memcpy(host_layer_in_batch, hy, static_cast<size_t>(total_out) * sizeof(f32));
    if (has_inject && host_inject_batch != nullptr) {
        std::memcpy(host_inject_batch, hy + off_inj, static_cast<size_t>(total_inj) * sizeof(f32));
    }
    return Status::ok();
#else
    (void)down_vram; (void)down_type_id; (void)up_vram; (void)up_type_id;
    (void)has_inject; (void)host_xn_batch; (void)host_layer_in_batch; (void)host_inject_batch;
    (void)batch_m; (void)hc; (void)hs; (void)lr;
    (void)norm_vram; (void)rms_norm_eps;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::shared_expert_async(const VramAllocation& gate_vram, u32 gate_type,
                                        const VramAllocation& up_vram, u32 up_type,
                                        const VramAllocation& down_vram, u32 down_type,
                                        const f32* host_input, u32 hs, u32 sh_inter) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!gate_vram.valid() || !up_vram.valid() || !down_vram.valid() || !host_input || hs == 0 || sh_inter == 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for shared_expert_async");
    }
    if (hs > kScratchMaxXFloats || static_cast<u64>(hs) + 2ULL * sh_inter > kScratchMaxYFloats) {
        return Status::error(StatusCode::BoundsError, "shared_expert_async exceeds scratch buffers");
    }

    const u64 x_bytes = static_cast<u64>(hs) * sizeof(f32);
    std::memcpy(h_pinned_x_.ptr, host_input, static_cast<size_t>(x_bytes));
    Status st = copy_h2d_async(d_x_scratch_.ptr, h_pinned_x_.ptr, x_bytes);
    if (!st.is_ok()) return st;

    const f32* d_in = static_cast<const f32*>(d_x_scratch_.ptr);
    f32* d_out = static_cast<f32*>(d_y_scratch_.ptr);
    f32* d_gate = d_out + hs;
    f32* d_up = d_gate + sh_inter;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);

    auto launch_mv = [&](const VramAllocation& w, u32 tid, const f32* x_ptr, f32* y_ptr, u32 r, u32 c) -> cudaError_t {
        switch (tid) {
            case kGgmlTypeF32:  return kernels::launch_gemv_f32(static_cast<const f32*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeF16:  return kernels::launch_vec_dot_f16(static_cast<const u16*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeBF16: return kernels::launch_vec_dot_bf16(static_cast<const u16*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeQ4_0: return kernels::launch_vec_dot_q4_0(static_cast<const BlockQ4_0*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeQ8_0: return kernels::launch_vec_dot_q8_0(static_cast<const BlockQ8_0*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            case kGgmlTypeQ4_K: return kernels::launch_vec_dot_q4_k(static_cast<const BlockQ4_K*>(w.ptr), x_ptr, y_ptr, r, c, stream);
            default: return cudaErrorInvalidValue;
        }
    };

    st = cuda_status(launch_mv(gate_vram, gate_type, d_in, d_gate, sh_inter, hs), "shared_gate");
    if (!st.is_ok()) return st;
    st = cuda_status(launch_mv(up_vram, up_type, d_in, d_up, sh_inter, hs), "shared_up");
    if (!st.is_ok()) return st;
    st = cuda_status(kernels::launch_swiglu_mul(d_gate, d_up, d_gate, sh_inter, stream), "shared_swiglu");
    if (!st.is_ok()) return st;
    st = cuda_status(launch_mv(down_vram, down_type, d_gate, d_out, hs, sh_inter), "shared_down");
    if (!st.is_ok()) return st;
    Status st_d2h = copy_d2h_async(h_pinned_y_.ptr, d_out, x_bytes);
    if (st_d2h.is_ok() && cuda_kick_c065_enabled()) {
        (void)cudaStreamQuery(stream);
    }
    return st_d2h;
#else
    (void)gate_vram; (void)gate_type; (void)up_vram; (void)up_type;
    (void)down_vram; (void)down_type; (void)host_input; (void)hs; (void)sh_inter;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::shared_expert_finish(f32* host_out, u32 hs) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!host_out || hs == 0 || hs > kScratchMaxYFloats) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for shared_expert_finish");
    }
    Status st = synchronize();
    if (!st.is_ok()) return st;
    std::memcpy(host_out, h_pinned_y_.ptr, static_cast<size_t>(hs) * sizeof(f32));
    return Status::ok();
#else
    (void)host_out; (void)hs;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::shared_expert_batch_async(const VramAllocation& gate_vram, u32 gate_type,
                                              const VramAllocation& up_vram, u32 up_type,
                                              const VramAllocation& down_vram, u32 down_type,
                                              const f32* host_input_batch, u32 batch_m, u32 hs, u32 sh_inter) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!gate_vram.valid() || !up_vram.valid() || !down_vram.valid() || !host_input_batch ||
        batch_m == 0 || batch_m > 256u || hs == 0 || sh_inter == 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for shared_expert_batch_async");
    }
    if (batch_m == 1u) {
        return shared_expert_async(gate_vram, gate_type, up_vram, up_type, down_vram, down_type,
                                   host_input_batch, hs, sh_inter);
    }
    const u64 x_floats = static_cast<u64>(batch_m) * hs;
    const u64 g_floats = static_cast<u64>(batch_m) * sh_inter;
    if (x_floats > kScratchMaxXFloats || x_floats + 2ULL * g_floats > kScratchMaxYFloats) {
        return Status::error(StatusCode::BoundsError, "shared_expert_batch_async exceeds scratch buffers");
    }
    if (gate_type != kGgmlTypeQ8_0 || up_type != kGgmlTypeQ8_0 || down_type != kGgmlTypeQ8_0) {
        return Status::error(StatusCode::UnsupportedFormat, "shared_expert_batch_async supports Q8_0");
    }

    const u64 x_bytes = x_floats * sizeof(f32);
    std::memcpy(h_pinned_x_.ptr, host_input_batch, static_cast<size_t>(x_bytes));

    const f32* d_in = static_cast<const f32*>(d_x_scratch_.ptr);
    f32* d_out = static_cast<f32*>(d_y_scratch_.ptr);
    f32* d_gate = d_out + x_floats;
    f32* d_up = d_gate + g_floats;
    cudaStream_t stream = static_cast<cudaStream_t>(stream_);

    auto enqueue_body = [&]() -> bool {
        if (cudaMemcpyAsync(d_x_scratch_.ptr, h_pinned_x_.ptr, x_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }
        if (kernels::launch_gemm_batch_q8_0_ex(
                static_cast<const BlockQ8_0*>(gate_vram.ptr), d_in, d_gate, batch_m, sh_inter, hs, stream, false) != cudaSuccess) {
            return false;
        }
        if (kernels::launch_gemm_batch_q8_0_ex(
                static_cast<const BlockQ8_0*>(up_vram.ptr), d_in, d_up, batch_m, sh_inter, hs, stream, true) != cudaSuccess) {
            return false;
        }
        if (kernels::launch_swiglu_mul(d_gate, d_up, d_gate, static_cast<u32>(g_floats), stream) != cudaSuccess) {
            return false;
        }
        if (kernels::launch_gemm_batch_q8_0(
                static_cast<const BlockQ8_0*>(down_vram.ptr), d_gate, d_out, batch_m, hs, sh_inter, stream) != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(h_pinned_y_.ptr, d_out, x_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
        return true;
    };

    // Campaign 070: capture the fixed shared-expert batch pipeline (H2D + 3 GEMMs + SwiGLU + D2H)
    // into a per-M CUDA graph so each layer spends one graph-launch API call instead of six runtime calls.
    static const bool shared_graph_disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_SHARED_GRAPH_C070");
        return v != nullptr && v[0] == '1';
    }();
    if (!shared_graph_disabled && batch_m <= 4u) {
        void* g_exec = nullptr;
        for (const auto& e : shared_batch_graphs_) {
            if (e.gate == gate_vram.ptr && e.up == up_vram.ptr && e.down == down_vram.ptr &&
                e.hs == hs && e.sh_inter == sh_inter && e.batch_m == batch_m) {
                g_exec = e.exec;
                break;
            }
        }
        if (g_exec == nullptr) {
            if (shared_batch_graphs_.size() >= 256u) {
                for (auto& e : shared_batch_graphs_) {
                    if (e.exec != nullptr) {
                        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(e.exec));
                    }
                }
                shared_batch_graphs_.clear();
            }
            // Warmup allocates preq scratch buffers before stream capture.
            if (!enqueue_body()) {
                return cuda_status(cudaGetLastError(), "shared_batch_warmup");
            }
            (void)cudaStreamSynchronize(stream);
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                const bool cap_ok = enqueue_body();
                const cudaError_t cap_err = cudaStreamEndCapture(stream, &graph);
                if (cap_err == cudaSuccess && cap_ok && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                        g_exec = exec;
                        SharedGraphEntry entry{};
                        entry.gate = gate_vram.ptr;
                        entry.up = up_vram.ptr;
                        entry.down = down_vram.ptr;
                        entry.hs = hs;
                        entry.sh_inter = sh_inter;
                        entry.batch_m = batch_m;
                        entry.exec = exec;
                        shared_batch_graphs_.push_back(entry);
                    }
                    cudaGraphDestroy(graph);
                } else {
                    if (graph != nullptr) {
                        cudaGraphDestroy(graph);
                    }
                    (void)cudaGetLastError();
                }
            }
        }
        if (g_exec != nullptr) {
            if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(g_exec), stream) != cudaSuccess) {
                return cuda_status(cudaGetLastError(), "shared_batch_graph_launch");
            }
            if (cuda_kick_c065_enabled()) {
                (void)cudaStreamQuery(stream);
            }
            pcie_h2d_bytes_.fetch_add(x_bytes, std::memory_order_relaxed);
            pcie_d2h_bytes_.fetch_add(x_bytes, std::memory_order_relaxed);
            return Status::ok();
        }
    }

    Status st = copy_h2d_async(d_x_scratch_.ptr, h_pinned_x_.ptr, x_bytes);
    if (!st.is_ok()) return st;
    st = cuda_status(kernels::launch_gemm_batch_q8_0_ex(
        static_cast<const BlockQ8_0*>(gate_vram.ptr), d_in, d_gate, batch_m, sh_inter, hs, stream, false),
        "shared_batch_gate");
    if (!st.is_ok()) return st;
    st = cuda_status(kernels::launch_gemm_batch_q8_0_ex(
        static_cast<const BlockQ8_0*>(up_vram.ptr), d_in, d_up, batch_m, sh_inter, hs, stream, true),
        "shared_batch_up");
    if (!st.is_ok()) return st;
    st = cuda_status(kernels::launch_swiglu_mul(
        d_gate, d_up, d_gate, static_cast<u32>(g_floats), stream),
        "shared_batch_swiglu");
    if (!st.is_ok()) return st;
    st = cuda_status(kernels::launch_gemm_batch_q8_0(
        static_cast<const BlockQ8_0*>(down_vram.ptr), d_gate, d_out, batch_m, hs, sh_inter, stream),
        "shared_batch_down");
    if (!st.is_ok()) return st;
    Status st_d2h = copy_d2h_async(h_pinned_y_.ptr, d_out, x_bytes);
    if (st_d2h.is_ok() && cuda_kick_c065_enabled()) {
        (void)cudaStreamQuery(stream);
    }
    return st_d2h;
#else
    (void)gate_vram; (void)gate_type; (void)up_vram; (void)up_type;
    (void)down_vram; (void)down_type; (void)host_input_batch;
    (void)batch_m; (void)hs; (void)sh_inter;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

void* CudaBackend::record_shared_event() noexcept {
#ifdef WININFER_ENABLE_CUDA
    if (!available_ || stream_ == nullptr || shared_event_ == nullptr) {
        return nullptr;
    }
    if (cudaEventRecord(static_cast<cudaEvent_t>(shared_event_),
                        static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        return nullptr;
    }
    return shared_event_;
#else
    return nullptr;
#endif
}

Status CudaBackend::shared_expert_batch_finish(f32* host_out_batch, u32 batch_m, u32 hs) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    const u64 x_floats = static_cast<u64>(batch_m) * hs;
    if (!host_out_batch || batch_m == 0 || hs == 0 || x_floats > kScratchMaxYFloats) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for shared_expert_batch_finish");
    }
    Status st = synchronize();
    if (!st.is_ok()) return st;
    std::memcpy(host_out_batch, h_pinned_y_.ptr, static_cast<size_t>(x_floats * sizeof(f32)));
    return Status::ok();
#else
    (void)host_out_batch; (void)batch_m; (void)hs;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

Status CudaBackend::indexer_score_sync(const f32* host_q_sum,
                                         const f32* host_k_idx,
                                         f32* host_s_out,
                                         u32 batch_m,
                                         u32 seq_len,
                                         u32 head_dim,
                                         u64 gpu_budget_mb) {
#ifdef WININFER_ENABLE_CUDA
    if (!available_) {
        return Status::error(StatusCode::NotImplemented, "CUDA backend is not initialized");
    }
    if (!host_q_sum || !host_k_idx || !host_s_out ||
        batch_m == 0 || seq_len == 0 || head_dim == 0) {
        return Status::error(StatusCode::InvalidArgument, "Invalid arguments for indexer_score_sync");
    }

    const u64 budget_bytes = gpu_budget_mb * 1024ULL * 1024ULL;
    const u64 q_bytes = static_cast<u64>(batch_m) * head_dim * sizeof(f32);
    const u64 per_token_bytes = (static_cast<u64>(head_dim) + batch_m) * sizeof(f32);
    if (gpu_budget_mb == 0 || q_bytes + per_token_bytes > budget_bytes) {
        return Status::error(StatusCode::BoundsError, "indexer_score_sync exceeds gpu_budget_mb");
    }

    const u64 max_tile_t = (budget_bytes - q_bytes) / per_token_bytes;
    const u32 tile_t = static_cast<u32>((std::min<u64>)(seq_len, max_tile_t));
    if (tile_t == 0) {
        return Status::error(StatusCode::BoundsError, "indexer_score_sync tile_t is zero");
    }

    const u64 k_tile_bytes = static_cast<u64>(tile_t) * head_dim * sizeof(f32);
    const u64 s_tile_bytes = static_cast<u64>(batch_m) * tile_t * sizeof(f32);

    auto ensure_vram = [&](VramAllocation& buf, u64 needed_bytes) -> Status {
        if (buf.valid() && buf.bytes >= needed_bytes) {
            return Status::ok();
        }
        if (buf.valid()) {
            Status fst = free_vram(buf);
            if (!fst.is_ok()) return fst;
        }
        auto res = allocate_vram(needed_bytes);
        if (!res.is_ok()) {
            return res.status();
        }
        buf = res.value();
        return Status::ok();
    };

    Status st = ensure_vram(d_idx_q_, q_bytes);
    if (!st.is_ok()) return st;
    st = ensure_vram(d_idx_k_, k_tile_bytes);
    if (!st.is_ok()) return st;
    st = ensure_vram(d_idx_s_, s_tile_bytes);
    if (!st.is_ok()) return st;

    st = copy_h2d_async(d_idx_q_.ptr, host_q_sum, q_bytes);
    if (!st.is_ok()) return st;

    cudaStream_t stream = static_cast<cudaStream_t>(stream_);
    std::vector<f32> s_tile_host;
    const bool tiled = (tile_t < seq_len);
    if (tiled) {
        s_tile_host.resize(static_cast<size_t>(batch_m) * tile_t);
    }

    for (u32 t0 = 0; t0 < seq_len; t0 += tile_t) {
        const u32 cur_t = (std::min<u32>)(tile_t, seq_len - t0);
        const u64 cur_k_bytes = static_cast<u64>(cur_t) * head_dim * sizeof(f32);
        const u64 cur_s_bytes = static_cast<u64>(batch_m) * cur_t * sizeof(f32);

        st = copy_h2d_async(d_idx_k_.ptr,
                            host_k_idx + static_cast<u64>(t0) * head_dim,
                            cur_k_bytes);
        if (!st.is_ok()) return st;

        const cudaError_t err = kernels::launch_indexer_score_f32(
            static_cast<const f32*>(d_idx_q_.ptr),
            static_cast<const f32*>(d_idx_k_.ptr),
            static_cast<f32*>(d_idx_s_.ptr),
            batch_m,
            cur_t,
            head_dim,
            stream);
        st = cuda_status(err, "launch_indexer_score_f32");
        if (!st.is_ok()) return st;

        if (!tiled) {
            st = copy_d2h_async(host_s_out, d_idx_s_.ptr, cur_s_bytes);
            if (!st.is_ok()) return st;
            st = synchronize();
            if (!st.is_ok()) return st;
        } else {
            st = copy_d2h_async(s_tile_host.data(), d_idx_s_.ptr, cur_s_bytes);
            if (!st.is_ok()) return st;
            st = synchronize();
            if (!st.is_ok()) return st;
            for (u32 m = 0; m < batch_m; ++m) {
                std::memcpy(host_s_out + static_cast<u64>(m) * seq_len + t0,
                            s_tile_host.data() + static_cast<u64>(m) * cur_t,
                            static_cast<size_t>(cur_t) * sizeof(f32));
            }
        }
    }

    return Status::ok();
#else
    (void)host_q_sum; (void)host_k_idx; (void)host_s_out;
    (void)batch_m; (void)seq_len; (void)head_dim; (void)gpu_budget_mb;
    return Status::error(StatusCode::NotImplemented, "CUDA backend is unavailable");
#endif
}

}  // namespace wininfer::cuda
