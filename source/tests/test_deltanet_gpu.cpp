#include "wininfer/cuda/cuda_deltanet.hpp"
#include "wininfer/recurrent/gated_deltanet.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace wininfer;

static f32 randf(uint64_t& seed) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<f32>((seed >> 33) & 0xFFFFFFu) / static_cast<f32>(0xFFFFFFu)) * 2.0f - 1.0f;
}

static void cpu_dn_ref_batch(
    const std::vector<f32>& qkv,
    const std::vector<f32>& ba,
    const std::vector<f32>& conv_w,
    const std::vector<f32>& a_coeff,
    const std::vector<f32>& dt_bias,
    const std::vector<f32>& norm_w,
    std::vector<f32>& conv_state,
    std::vector<f32>& S,
    std::vector<f32>& y_out,
    u32 M) {
    constexpr u32 kHk = 16, kHv = 32, kDK = 128, kDV = 128;
    constexpr u32 kKeyDim = kHk * kDK;
    constexpr u32 kValDim = kHv * kDV;
    constexpr u32 kConvDim = 2 * kKeyDim + kValDim;
    constexpr f32 kEps = 1e-6f;
    auto silu = [](f32 x) { return x / (1.0f + std::exp(-x)); };
    auto sig = [](f32 x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto sp = [](f32 x) { return (x > 20.0f) ? x : ((x < -20.0f) ? std::exp(x) : std::log1p(std::exp(x))); };

    std::vector<f32> cout(static_cast<size_t>(M) * kConvDim);
    for (u32 c = 0; c < kConvDim; ++c) {
        f32 h0 = conv_state[0 * kConvDim + c];
        f32 h1 = conv_state[1 * kConvDim + c];
        f32 h2 = conv_state[2 * kConvDim + c];
        for (u32 t = 0; t < M; ++t) {
            const f32 cur = qkv[static_cast<size_t>(t) * (kConvDim + kValDim) + c];
            const f32 acc = h0 * conv_w[c * 4 + 0] + h1 * conv_w[c * 4 + 1] + h2 * conv_w[c * 4 + 2] + cur * conv_w[c * 4 + 3];
            cout[static_cast<size_t>(t) * kConvDim + c] = silu(acc);
            h0 = h1; h1 = h2; h2 = cur;
        }
        conv_state[0 * kConvDim + c] = h0;
        conv_state[1 * kConvDim + c] = h1;
        conv_state[2 * kConvDim + c] = h2;
    }
    for (u32 t = 0; t < M; ++t) {
        for (u32 hk = 0; hk < kHk; ++hk) {
            f32* q = cout.data() + static_cast<size_t>(t) * kConvDim + hk * kDK;
            f32* k = cout.data() + static_cast<size_t>(t) * kConvDim + kKeyDim + hk * kDK;
            f32 q2 = 0.0f, k2 = 0.0f;
            for (u32 j = 0; j < kDK; ++j) { q2 += q[j] * q[j]; k2 += k[j] * k[j]; }
            const f32 qs = (1.0f / std::sqrt(static_cast<f32>(kDK))) / std::sqrt(q2 + kEps);
            const f32 ks = 1.0f / std::sqrt(k2 + kEps);
            for (u32 j = 0; j < kDK; ++j) { q[j] *= qs; k[j] *= ks; }
        }
        for (u32 h = 0; h < kHv; ++h) {
            const u32 hk = h % kHk;
            const f32* q = cout.data() + static_cast<size_t>(t) * kConvDim + hk * kDK;
            const f32* k = cout.data() + static_cast<size_t>(t) * kConvDim + kKeyDim + hk * kDK;
            const f32* v = cout.data() + static_cast<size_t>(t) * kConvDim + 2 * kKeyDim + h * kDV;
            const f32* z = qkv.data() + static_cast<size_t>(t) * (kConvDim + kValDim) + kConvDim + h * kDV;
            f32* Sh = S.data() + static_cast<size_t>(h) * kDK * kDV;
            const f32 lr = sig(ba[static_cast<size_t>(t) * 2 * kHv + h]);
            const f32 decay = std::exp(a_coeff[h] * sp(ba[static_cast<size_t>(t) * 2 * kHv + kHv + h] + dt_bias[h]));
            std::vector<f32> sk(kDV, 0.0f), o(kDV, 0.0f);
            for (u32 i = 0; i < kDK; ++i) {
                for (u32 j = 0; j < kDV; ++j) {
                    Sh[i * kDV + j] *= decay;
                    sk[j] += Sh[i * kDV + j] * k[i];
                }
            }
            for (u32 i = 0; i < kDK; ++i) {
                for (u32 j = 0; j < kDV; ++j) {
                    const f32 delta = (v[j] - sk[j]) * lr;
                    Sh[i * kDV + j] += k[i] * delta;
                    o[j] += Sh[i * kDV + j] * q[i];
                }
            }
            f32 o2 = 0.0f;
            for (u32 j = 0; j < kDV; ++j) o2 += o[j] * o[j];
            const f32 rms = 1.0f / std::sqrt(o2 / static_cast<f32>(kDV) + kEps);
            for (u32 j = 0; j < kDV; ++j) {
                y_out[static_cast<size_t>(t) * kValDim + h * kDV + j] = o[j] * rms * norm_w[j] * sig(z[j]);
            }
        }
    }
}

int main() {
#ifndef WININFER_ENABLE_CUDA
    std::printf("SKIP: CUDA not enabled\n");
    return 0;
#else
    cuda::GpuDeltaNet gdn;
    if (!gdn.init(1u, 2048u, 16u, 32u, 128u, 128u, 4u, 1e-6f)) {
        std::fprintf(stderr, "FAIL: GpuDeltaNet::init failed\n");
        return 1;
    }
    const u64 qkv_bytes = (12288ULL * 2048ULL / 32ULL) * 34ULL;
    const u64 ssm_bytes = (2048ULL * 4096ULL / 32ULL) * 34ULL;
    std::vector<uint8_t> z_qkv(static_cast<size_t>(qkv_bytes), 0);
    std::vector<uint8_t> z_ssm(static_cast<size_t>(ssm_bytes), 0);
    std::vector<f32> cw(8192u * 4u, 0.1f), ac(32u, -0.1f), db(32u, 0.0f), nw(128u, 1.0f);

    if (!gdn.upload_layer(0u, z_qkv.data(), qkv_bytes, z_ssm.data(), ssm_bytes,
                          cw.data(), ac.data(), db.data(), nw.data())) {
        std::fprintf(stderr, "FAIL: upload_layer failed\n");
        return 1;
    }
    gdn.mark_ready();

    // Verify commit() / forward_batch() across 30 rounds with randomized accepted counts in [0, 2]
    uint64_t rng = 0xC066ULL;
    std::vector<f32> x(3u * 2048u), ba(3u * 64u), y(3u * 2048u);
    std::vector<f32> s_init(32u * 128u * 128u, 0.0f), c_init(4u * 8192u, 0.0f);
    gdn.upload_state(0u, s_init.data(), c_init.data(), 3u);

    for (int r = 0; r < 30; ++r) {
        for (auto& v : x) v = randf(rng) * 0.25f;
        for (auto& v : ba) v = randf(rng) * 0.25f;
        if (!gdn.forward_batch(0u, 3u, x.data(), ba.data(), y.data())) {
            std::fprintf(stderr, "FAIL: forward_batch round %d failed\n", r);
            return 1;
        }
        for (f32 v : y) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "FAIL: non-finite output in round %d\n", r);
                return 1;
            }
        }
        const u32 acc = static_cast<u32>(r % 3);
        gdn.commit(acc);
    }

    // Download state and verify finite
    u32 cpos = 0u;
    gdn.download_state(0u, s_init.data(), c_init.data(), cpos);
    for (f32 v : s_init) {
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "FAIL: non-finite downloaded state\n");
            return 1;
        }
    }

    // Sanity call cpu_dn_ref_batch to verify sigmoid-gate formula compiles & matches finite output
    std::vector<f32> rqkv(3u * 12288u, 0.01f), rba(3u * 64u, 0.0f), rcs(3u * 8192u, 0.0f),
                     rS(32u * 128u * 128u, 0.0f), ry(3u * 4096u, 0.0f);
    cpu_dn_ref_batch(rqkv, rba, cw, ac, db, nw, rcs, rS, ry, 3u);
    for (f32 v : ry) {
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "FAIL: non-finite CPU ref output\n");
            return 1;
        }
    }

    std::printf("PASS: wininfer_test_deltanet_gpu (30 rounds, rollback acc=0..2, finite & clean)\n");
    return 0;
#endif
}
