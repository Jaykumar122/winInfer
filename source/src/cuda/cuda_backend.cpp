// Owner: Agent F (CUDA and Hybrid Scheduling)
// Optional CUDA Backend Implementation (GTX 1650 4 GB WDDM + CPU-only Stubs)

#include "wininfer/cuda/cuda_backend.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#ifdef WININFER_ENABLE_CUDA
#include <cuda_runtime.h>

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
    const cudaError_t err = cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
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
    return copy_d2h_async(h_pinned_y_.ptr, d_y_scratch_.ptr, y_bytes);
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
    const bool fast_type = (ggml_type_id == kGgmlTypeQ8_0 && (cols % kQ8_0BlockSize) == 0) ||
                           (ggml_type_id == kGgmlTypeBF16) ||
                           (ggml_type_id == kGgmlTypeQ4_0 && (cols % kQ4_0BlockSize) == 0);

    if (fast_type && batch_m <= kMaxBatchGemmM && total_x_floats <= kScratchMaxXFloats &&
        total_y_floats <= kScratchMaxYFloats) {
        const u64 x_bytes = total_x_floats * sizeof(f32);
        const u64 y_bytes = total_y_floats * sizeof(f32);
        std::memcpy(h_pinned_x_.ptr, host_X_flat, static_cast<size_t>(x_bytes));

        Status st = copy_h2d_async(d_x_scratch_.ptr, h_pinned_x_.ptr, x_bytes);
        if (!st.is_ok()) {
            return st;
        }

        const f32* d_X = static_cast<const f32*>(d_x_scratch_.ptr);
        f32* d_Y = static_cast<f32*>(d_y_scratch_.ptr);
        cudaStream_t stream = static_cast<cudaStream_t>(stream_);
        cudaError_t err = cudaSuccess;

        switch (ggml_type_id) {
            case kGgmlTypeQ8_0:
                err = kernels::launch_gemm_batch_q8_0(
                    static_cast<const BlockQ8_0*>(weight_vram.ptr),
                    d_X,
                    d_Y,
                    batch_m,
                    rows,
                    cols,
                    stream);
                break;
            case kGgmlTypeBF16:
                err = kernels::launch_gemm_batch_bf16(
                    static_cast<const u16*>(weight_vram.ptr), d_X, d_Y, batch_m, rows, cols, stream);
                break;
            case kGgmlTypeQ4_0:
                err = kernels::launch_gemm_batch_q4_0(
                    static_cast<const BlockQ4_0*>(weight_vram.ptr),
                    d_X,
                    d_Y,
                    batch_m,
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

        st = copy_d2h_async(h_pinned_y_.ptr, d_y_scratch_.ptr, y_bytes);
        if (!st.is_ok()) {
            return st;
        }
        st = synchronize();
        if (!st.is_ok()) {
            return st;
        }
        std::memcpy(host_Y_flat, h_pinned_y_.ptr, static_cast<size_t>(y_bytes));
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

}  // namespace wininfer::cuda
