#include "wininfer/cuda/cuda_backend.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace wininfer;

int main() {
#ifndef WININFER_ENABLE_CUDA
    std::printf("SKIP: CUDA not enabled\n");
    return 0;
#else
    cuda::CudaBackend cb;
    Status st = cb.initialize(0, 256ULL * 1024ULL * 1024ULL);
    if (!st.is_ok()) {
        std::printf("SKIP: CUDA unavailable (%s)\n", st.to_string().c_str());
        return 0;
    }

    constexpr u32 kHs = 2048u;
    constexpr u32 kSh = 512u;
    const u64 g_bytes = (static_cast<u64>(kSh) * kHs / 32ULL) * 34ULL;
    const u64 d_bytes = (static_cast<u64>(kHs) * kSh / 32ULL) * 34ULL;
    std::vector<uint8_t> zg(static_cast<size_t>(g_bytes), 0);
    std::vector<uint8_t> zu(static_cast<size_t>(g_bytes), 0);
    std::vector<uint8_t> zd(static_cast<size_t>(d_bytes), 0);

    auto vg = cb.allocate_vram(g_bytes);
    auto vu = cb.allocate_vram(g_bytes);
    auto vd = cb.allocate_vram(d_bytes);
    if (!vg.is_ok() || !vu.is_ok() || !vd.is_ok()) {
        std::fprintf(stderr, "FAIL: VRAM alloc failed\n");
        return 1;
    }
    cb.copy_h2d_sync(vg.value().ptr, zg.data(), g_bytes);
    cb.copy_h2d_sync(vu.value().ptr, zu.data(), g_bytes);
    cb.copy_h2d_sync(vd.value().ptr, zd.data(), d_bytes);

    for (u32 m = 1u; m <= 4u; ++m) {
        std::vector<f32> in(static_cast<size_t>(m) * kHs, 0.1f);
        std::vector<f32> out(static_cast<size_t>(m) * kHs, 1.0f);
        st = cb.shared_expert_batch_async(vg.value(), 8u, vu.value(), 8u, vd.value(), 8u,
                                          in.data(), m, kHs, kSh);
        if (!st.is_ok()) {
            std::fprintf(stderr, "FAIL: shared_expert_batch_async M=%u failed: %s\n", m, st.to_string().c_str());
            return 1;
        }
        st = cb.shared_expert_batch_finish(out.data(), m, kHs);
        if (!st.is_ok()) {
            std::fprintf(stderr, "FAIL: shared_expert_batch_finish M=%u failed: %s\n", m, st.to_string().c_str());
            return 1;
        }
        for (f32 v : out) {
            if (!std::isfinite(v) || std::fabs(v) > 1e-6f) {
                std::fprintf(stderr, "FAIL: M=%u expected 0, got %g\n", m, v);
                return 1;
            }
        }
    }
    cb.free_vram(vg.value());
    cb.free_vram(vu.value());
    cb.free_vram(vd.value());
    std::printf("PASS: wininfer_test_shared_gpu (M=1..4 async launch/finish verified)\n");
    return 0;
#endif
}
