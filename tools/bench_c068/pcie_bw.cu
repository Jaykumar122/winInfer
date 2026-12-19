#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

static void bench_size(size_t bytes, int iters) {
    void* h_pin = nullptr;
    void* d_buf = nullptr;
    cudaMallocHost(&h_pin, bytes);
    cudaMalloc(&d_buf, bytes);
    memset(h_pin, 0x5A, bytes);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    // Warmup
    cudaMemcpy(d_buf, h_pin, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(h_pin, d_buf, bytes, cudaMemcpyDeviceToHost);

    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        cudaMemcpyAsync(d_buf, h_pin, bytes, cudaMemcpyHostToDevice, 0);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float h2d_ms = 0.0f;
    cudaEventElapsedTime(&h2d_ms, e0, e1);

    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        cudaMemcpyAsync(h_pin, d_buf, bytes, cudaMemcpyDeviceToHost, 0);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float d2h_ms = 0.0f;
    cudaEventElapsedTime(&d2h_ms, e0, e1);

    const double gb = (static_cast<double>(bytes) * iters) / 1e9;
    printf("%4zu MiB: H2D = %6.2f GB/s (%6.3f ms) | D2H = %6.2f GB/s (%6.3f ms)\n",
           bytes / (1024ULL * 1024ULL),
           gb / (h2d_ms * 1e-3), h2d_ms / iters,
           gb / (d2h_ms * 1e-3), d2h_ms / iters);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_buf);
    cudaFreeHost(h_pin);
}

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s (SM %d.%d, PCIe Gen3 x8)\n", prop.name, prop.major, prop.minor);
    bench_size(1ULL * 1024ULL * 1024ULL, 100);
    bench_size(16ULL * 1024ULL * 1024ULL, 40);
    bench_size(128ULL * 1024ULL * 1024ULL, 15);
    return 0;
}
