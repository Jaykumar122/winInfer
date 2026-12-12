// Owner: Agent F (CUDA and Hybrid Scheduling)
// Optional CUDA Backend Implementation (GTX 1650 4 GB WDDM + CPU-only Stubs)

#include "wininfer/cuda/cuda_backend.hpp"

#include <algorithm>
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

    device_info_ = CudaDeviceInfo{};
    device_info_.device_id = device_id;
    device_info_.name = prop.name;
    device_info_.compute_major = prop.major;
    device_info_.compute_minor = prop.minor;
    device_info_.total_vram_bytes = static_cast<u64>(total_bytes);
    device_info_.free_vram_bytes = static_cast<u64>(free_bytes);
    device_info_.budget_vram_bytes =
        std::min<u64>(vram_budget_cap_bytes, static_cast<u64>(free_bytes));
    device_info_.multi_processor_count = prop.multiProcessorCount;
    device_info_.shared_mem_per_block = static_cast<u64>(prop.sharedMemPerBlock);
    device_info_.warp_size = prop.warpSize;

    stream_ = static_cast<void*>(stream);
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

}  // namespace wininfer::cuda
