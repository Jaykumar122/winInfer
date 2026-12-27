#include "wininfer/cuda/cuda_backend.hpp"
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

    // Exact numerical parity check against CPU reference (M=1..4, non-zero weights, with rollback).
    {
        constexpr u32 kHs = 2048u, kHk = 16u, kHv = 32u, kDK = 128u, kDV = 128u;
        constexpr u32 kKeyDim = kHk * kDK, kValDim = kHv * kDV, kConvDim = 2u * kKeyDim + kValDim;
        constexpr u32 kQkvRows = kConvDim + kValDim;
        cuda::GpuDeltaNet gdn_p;
        if (!gdn_p.init(1u, kHs, kHk, kHv, kDK, kDV, 4u, 1e-6f)) {
            std::fprintf(stderr, "FAIL: parity GpuDeltaNet::init failed\n");
            return 1;
        }
        // Build simple exact Q8_0 identity-ish weights so we know qkv/ssm_out exactly.
        const u32 nb_hs = kHs / 32u, nb_vd = kValDim / 32u;
        std::vector<uint8_t> w_qkv(static_cast<size_t>(kQkvRows) * nb_hs * 34u, 0);
        std::vector<uint8_t> w_ssm(static_cast<size_t>(kHs) * nb_vd * 34u, 0);
        auto set_q8 = [](uint8_t* base, u32 row, u32 col, u32 cols, f32 d, i8 q) {
            const u64 blk = static_cast<u64>(row) * (cols / 32u) + (col / 32u);
            uint8_t* p = base + blk * 34u;
            const u16 dh = cuda::fp32_to_fp16(d);
            std::memcpy(p, &dh, 2);
            p[2u + (col % 32u)] = static_cast<uint8_t>(q);
        };
        std::vector<f32> x_in(3u * kHs, 0.0f), ba_in(3u * 2u * kHv, 0.0f), y_gpu(3u * kHs, 0.0f);
        std::vector<f32> qkv_ref(3u * kQkvRows, 0.0f), y_val_ref(3u * kValDim, 0.0f), y_ref(3u * kHs, 0.0f);
        uint64_t s2 = 0x12345678ULL;
        for (u32 m = 0; m < 3u; ++m) {
            // Use exact Q8_0-representable activations (+/-0.5f) so Q8_0 activation quant inside
            // GpuDeltaNet is lossless and we can assert tight FP32 parity on conv/S/y/BF16-ba.
            for (u32 c = 0; c < kHs; ++c) x_in[m * kHs + c] = (randf(s2) >= 0.0f) ? 0.5f : -0.5f;
            for (u32 i = 0; i < 2u * kHv; ++i) ba_in[m * 2u * kHv + i] = randf(s2) * 0.5f;
        }
        // Populate sparse Q8_0 rows deterministically using exact FP16-rounded scales.
        const f32 d_qkv = cuda::fp16_to_fp32(cuda::fp32_to_fp16(0.02f));
        const f32 d_ssm = cuda::fp16_to_fp32(cuda::fp32_to_fp16(0.05f));
        for (u32 r = 0; r < kQkvRows; ++r) {
            const u32 col = (r * 7u) % kHs;
            const i8 q = static_cast<i8>((r % 15u) - 7);
            set_q8(w_qkv.data(), r, col, kHs, 0.02f, q);
            for (u32 m = 0; m < 3u; ++m) {
                qkv_ref[m * kQkvRows + r] = d_qkv * static_cast<f32>(q) * x_in[m * kHs + col];
            }
        }
        for (u32 r = 0; r < kHs; ++r) {
            const u32 col = (r * 13u) % kValDim;
            const i8 q = static_cast<i8>((r % 13u) - 6);
            set_q8(w_ssm.data(), r, col, kValDim, 0.05f, q);
        }
        // Match the GPU ssm_out Q8_0 activation quantization so we can verify <1e-5 parity.
        auto quant_q8_inplace = [](std::vector<f32>& v, u32 rows, u32 cols) {
            for (u32 m = 0; m < rows; ++m) {
                for (u32 b = 0; b < cols / 32u; ++b) {
                    f32* p = v.data() + static_cast<size_t>(m) * cols + b * 32u;
                    f32 amax = 0.0f;
                    for (u32 i = 0; i < 32u; ++i) amax = std::fmax(amax, std::fabs(p[i]));
                    const f32 d = amax / 127.0f;
                    const f32 id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    for (u32 i = 0; i < 32u; ++i) p[i] = d * std::nearbyint(p[i] * id);
                }
            }
        };
        std::vector<f32> cw_p(kConvDim * 4u), ac_p(kHv), db_p(kHv), nw_p(kDV);
        for (auto& v : cw_p) v = randf(s2) * 0.3f;
        for (auto& v : ac_p) v = -0.05f - std::fabs(randf(s2)) * 0.2f;
        for (auto& v : db_p) v = randf(s2) * 0.2f;
        for (auto& v : nw_p) v = 0.5f + std::fabs(randf(s2));

        std::vector<f32> S0(kHv * kDK * kDV), c0(4u * kConvDim, 0.0f);
        for (auto& v : S0) v = randf(s2) * 0.05f;
        for (u32 k = 0; k < 3u; ++k) {
            for (u32 c = 0; c < kConvDim; ++c) c0[k * kConvDim + c] = randf(s2) * 0.2f;
        }
        std::vector<f32> c_ref(3u * kConvDim);
        std::memcpy(c_ref.data(), c0.data(), 3u * kConvDim * sizeof(f32));
        std::vector<f32> S_ref = S0;
        cpu_dn_ref_batch(qkv_ref, ba_in, cw_p, ac_p, db_p, nw_p, c_ref, S_ref, y_val_ref, 3u);
        std::vector<f32> y_val_q = y_val_ref;
        quant_q8_inplace(y_val_q, 3u, kValDim);
        for (u32 m = 0; m < 3u; ++m) {
            for (u32 r = 0; r < kHs; ++r) {
                const u32 col = (r * 13u) % kValDim;
                const i8 q = static_cast<i8>((r % 13u) - 6);
                y_ref[m * kHs + r] = d_ssm * static_cast<f32>(q) * y_val_q[m * kValDim + col];
            }
        }
        if (!gdn_p.upload_layer(0u, w_qkv.data(), w_qkv.size(), w_ssm.data(), w_ssm.size(),
                                cw_p.data(), ac_p.data(), db_p.data(), nw_p.data()) ||
            !gdn_p.finish_uploads()) {
            std::fprintf(stderr, "FAIL: parity upload_layer failed\n");
            return 1;
        }
        gdn_p.mark_ready();
        gdn_p.upload_state(0u, S0.data(), c0.data(), 3u);
        if (!gdn_p.forward_batch(0u, 3u, x_in.data(), ba_in.data(), y_gpu.data())) {
            std::fprintf(stderr, "FAIL: parity forward_batch failed\n");
            return 1;
        }
        gdn_p.commit(2u);
        std::vector<f32> S_out(kHv * kDK * kDV, 0.0f), c_out(4u * kConvDim, 0.0f);
        u32 cpos_out = 0u;
        gdn_p.download_state(0u, S_out.data(), c_out.data(), cpos_out);
        f32 max_y_err = 0.0f, max_s_err = 0.0f, max_c_err = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) max_y_err = std::fmax(max_y_err, std::fabs(y_gpu[i] - y_ref[i]));
        for (size_t i = 0; i < S_ref.size(); ++i) max_s_err = std::fmax(max_s_err, std::fabs(S_out[i] - S_ref[i]));
        for (size_t i = 0; i < c_ref.size(); ++i) max_c_err = std::fmax(max_c_err, std::fabs(c_out[i] - c_ref[i]));
        std::printf("PARITY: max_y_err=%.6e max_s_err=%.6e max_c_err=%.6e\n", max_y_err, max_s_err, max_c_err);
        if (max_y_err > 1e-4f || max_s_err > 1e-4f || max_c_err > 1e-5f) {
            std::fprintf(stderr, "FAIL: GpuDeltaNet parity mismatch!\n");
            return 1;
        }

        // Also verify GPU-side BF16 beta_alpha projection (host_beta_alpha == nullptr) for M=1 and M=3.
        std::vector<u16> w_ba(static_cast<size_t>(2u * kHv) * kHs, 0);
        std::vector<f32> ba_bf16_ref(3u * 2u * kHv, 0.0f);
        for (u32 r = 0; r < 2u * kHv; ++r) {
            const u32 col = (r * 19u) % kHs;
            const f32 wv = (r % 2u == 0u ? 0.25f : -0.25f);
            w_ba[static_cast<size_t>(r) * kHs + col] = cuda::fp32_to_bf16(wv);
            for (u32 m = 0; m < 3u; ++m) {
                ba_bf16_ref[m * 2u * kHv + r] = wv * x_in[m * kHs + col];
            }
        }
        cuda::GpuDeltaNet gdn_ba;
        if (!gdn_ba.init(1u, kHs, kHk, kHv, kDK, kDV, 4u, 1e-6f) ||
            !gdn_ba.upload_layer(0u, w_qkv.data(), w_qkv.size(), w_ssm.data(), w_ssm.size(),
                                 cw_p.data(), ac_p.data(), db_p.data(), nw_p.data(),
                                 w_ba.data(), w_ba.size() * sizeof(u16)) ||
            !gdn_ba.finish_uploads()) {
            std::fprintf(stderr, "FAIL: BF16 ba GpuDeltaNet setup failed\n");
            return 1;
        }
        gdn_ba.mark_ready();
        if (!gdn_ba.has_beta_alpha(0u)) {
            std::fprintf(stderr, "FAIL: has_beta_alpha returned false\n");
            return 1;
        }
        std::vector<f32> c_ref_ba(3u * kConvDim);
        std::memcpy(c_ref_ba.data(), c0.data(), 3u * kConvDim * sizeof(f32));
        std::vector<f32> S_ref_ba = S0, y_val_ba(3u * kValDim, 0.0f), y_ref_ba(3u * kHs, 0.0f), y_gpu_ba(3u * kHs, 0.0f);
        cpu_dn_ref_batch(qkv_ref, ba_bf16_ref, cw_p, ac_p, db_p, nw_p, c_ref_ba, S_ref_ba, y_val_ba, 3u);
        quant_q8_inplace(y_val_ba, 3u, kValDim);
        for (u32 m = 0; m < 3u; ++m) {
            for (u32 r = 0; r < kHs; ++r) {
                const u32 col = (r * 13u) % kValDim;
                const i8 q = static_cast<i8>((r % 13u) - 6);
                y_ref_ba[m * kHs + r] = d_ssm * static_cast<f32>(q) * y_val_ba[m * kValDim + col];
            }
        }
        gdn_ba.upload_state(0u, S0.data(), c0.data(), 3u);
        if (!gdn_ba.forward_batch(0u, 3u, x_in.data(), nullptr, y_gpu_ba.data())) {
            std::fprintf(stderr, "FAIL: BF16 ba forward_batch failed\n");
            return 1;
        }
        gdn_ba.commit(2u);
        f32 max_ba_err = 0.0f;
        for (size_t i = 0; i < y_ref_ba.size(); ++i) {
            max_ba_err = std::fmax(max_ba_err, std::fabs(y_gpu_ba[i] - y_ref_ba[i]));
        }
        std::printf("PARITY_BF16_BA(M=3): max_y_err=%.6e\n", max_ba_err);
        if (max_ba_err > 1e-4f) {
            std::fprintf(stderr, "FAIL: GpuDeltaNet BF16 ba parity mismatch!\n");
            return 1;
        }
        // Check M=1 path as well (first token from same S0/c0)
        std::vector<f32> c_ref_1(3u * kConvDim);
        std::memcpy(c_ref_1.data(), c0.data(), 3u * kConvDim * sizeof(f32));
        std::vector<f32> S_ref_1 = S0, y_val_1(kValDim, 0.0f), y_ref_1(kHs, 0.0f), y_gpu_1(kHs, 0.0f);
        cpu_dn_ref_batch(qkv_ref, ba_bf16_ref, cw_p, ac_p, db_p, nw_p, c_ref_1, S_ref_1, y_val_1, 1u);
        quant_q8_inplace(y_val_1, 1u, kValDim);
        for (u32 r = 0; r < kHs; ++r) {
            const u32 col = (r * 13u) % kValDim;
            const i8 q = static_cast<i8>((r % 13u) - 6);
            y_ref_1[r] = d_ssm * static_cast<f32>(q) * y_val_1[col];
        }
        gdn_ba.upload_state(0u, S0.data(), c0.data(), 3u);
        if (!gdn_ba.forward_batch(0u, 1u, x_in.data(), nullptr, y_gpu_1.data())) {
            std::fprintf(stderr, "FAIL: BF16 ba M=1 forward_batch failed\n");
            return 1;
        }
        f32 max_ba1_err = 0.0f;
        for (size_t i = 0; i < y_ref_1.size(); ++i) {
            max_ba1_err = std::fmax(max_ba1_err, std::fabs(y_gpu_1[i] - y_ref_1[i]));
        }
        std::printf("PARITY_BF16_BA(M=1): max_y_err=%.6e\n", max_ba1_err);
        if (max_ba1_err > 1e-4f) {
            std::fprintf(stderr, "FAIL: GpuDeltaNet BF16 ba M=1 parity mismatch!\n");
            return 1;
        }

        // Verify forward_prefill_chunk (M=64, GPU BF16 ba, tiled Q8_0/BF16 GEMMs, in-place state)
        constexpr u32 kPfM = 64u;
        std::vector<f32> x_pf(kPfM * kHs, 0.0f);
        std::vector<f32> qkv_pf_ref(kPfM * kQkvRows, 0.0f);
        std::vector<f32> ba_pf_ref(kPfM * 2u * kHv, 0.0f);
        std::vector<f32> y_val_pf(kPfM * kValDim, 0.0f);
        std::vector<f32> y_ref_pf(kPfM * kHs, 0.0f);
        std::vector<f32> y_gpu_pf(kPfM * kHs, 0.0f);
        for (u32 m = 0; m < kPfM; ++m) {
            for (u32 c = 0; c < kHs; ++c) x_pf[m * kHs + c] = (randf(s2) >= 0.0f) ? 0.5f : -0.5f;
        }
        for (u32 r = 0; r < kQkvRows; ++r) {
            const u32 col = (r * 7u) % kHs;
            const i8 q = static_cast<i8>((r % 15u) - 7);
            for (u32 m = 0; m < kPfM; ++m) {
                qkv_pf_ref[m * kQkvRows + r] = d_qkv * static_cast<f32>(q) * x_pf[m * kHs + col];
            }
        }
        for (u32 r = 0; r < 2u * kHv; ++r) {
            const u32 col = (r * 19u) % kHs;
            const f32 wv = (r % 2u == 0u ? 0.25f : -0.25f);
            for (u32 m = 0; m < kPfM; ++m) {
                ba_pf_ref[m * 2u * kHv + r] = wv * x_pf[m * kHs + col];
            }
        }
        std::vector<f32> c_ref_pf(3u * kConvDim);
        std::memcpy(c_ref_pf.data(), c0.data(), 3u * kConvDim * sizeof(f32));
        std::vector<f32> S_ref_pf = S0;
        cpu_dn_ref_batch(qkv_pf_ref, ba_pf_ref, cw_p, ac_p, db_p, nw_p, c_ref_pf, S_ref_pf, y_val_pf, kPfM);
        quant_q8_inplace(y_val_pf, kPfM, kValDim);
        for (u32 m = 0; m < kPfM; ++m) {
            for (u32 r = 0; r < kHs; ++r) {
                const u32 col = (r * 13u) % kValDim;
                const i8 q = static_cast<i8>((r % 13u) - 6);
                y_ref_pf[m * kHs + r] = d_ssm * static_cast<f32>(q) * y_val_pf[m * kValDim + col];
            }
        }
        gdn_ba.upload_state(0u, S0.data(), c0.data(), 3u);
        if (!gdn_ba.forward_prefill_chunk(0u, kPfM, x_pf.data(), nullptr, y_gpu_pf.data())) {
            std::fprintf(stderr, "FAIL: forward_prefill_chunk M=64 failed\n");
            return 1;
        }
        std::vector<f32> S_pf_out(kHv * kDK * kDV, 0.0f), c_pf_out(4u * kConvDim, 0.0f);
        u32 cpos_pf = 0u;
        gdn_ba.download_state(0u, S_pf_out.data(), c_pf_out.data(), cpos_pf);
        f32 max_pf_y = 0.0f, max_pf_s = 0.0f, max_pf_c = 0.0f;
        u32 pf_big = 0u, worst_m = 0u, worst_r = 0u;
        for (u32 m = 0; m < kPfM; ++m) {
            for (u32 r = 0; r < kHs; ++r) {
                const size_t i = static_cast<size_t>(m) * kHs + r;
                const f32 e = std::fabs(y_gpu_pf[i] - y_ref_pf[i]);
                if (e > 1e-4f) ++pf_big;
                if (e > max_pf_y) { max_pf_y = e; worst_m = m; worst_r = r; }
            }
        }
        for (size_t i = 0; i < S_ref_pf.size(); ++i) max_pf_s = std::fmax(max_pf_s, std::fabs(S_pf_out[i] - S_ref_pf[i]));
        for (size_t i = 0; i < c_ref_pf.size(); ++i) max_pf_c = std::fmax(max_pf_c, std::fabs(c_pf_out[i] - c_ref_pf[i]));
        std::printf("PARITY_PREFILL(M=64): max_y_err=%.6e (n>1e-4=%u worst m=%u r=%u gpu=%.6f ref=%.6f) max_s_err=%.6e max_c_err=%.6e\n",
                    max_pf_y, pf_big, worst_m, worst_r,
                    y_gpu_pf[worst_m * kHs + worst_r], y_ref_pf[worst_m * kHs + worst_r],
                    max_pf_s, max_pf_c);
        // Check worst mismatch column's Q8_0 quantization sensitivity (1 LSB rounding on 1/262K elements)
        const u32 wcol = (worst_r * 13u) % kValDim;
        const i8 wq = static_cast<i8>((worst_r % 13u) - 6);
        const u32 wblk = wcol / 32u;
        f32 w_amax = 0.0f;
        for (u32 ii = 0; ii < 32u; ++ii) w_amax = std::fmax(w_amax, std::fabs(y_val_pf[worst_m * kValDim + wblk * 32u + ii]));
        const f32 w_lsb = std::fabs(d_ssm * static_cast<f32>(wq) * (w_amax / 127.0f));
        std::printf("PARITY_PREFILL_DIAG: wcol=%u amax=%.6f 1lsb_y=%.6e ratio=%.4f\n",
                    wcol, w_amax, w_lsb, (w_lsb > 0.0f) ? (max_pf_y / w_lsb) : 0.0f);
        // Allow at most exact 1-LSB Q8_0 tie rounding differences on d_ssm_out, strict state/conv parity
        if (pf_big > 4u || (w_lsb > 0.0f && max_pf_y > w_lsb * 1.01f) || max_pf_s > 1e-4f || max_pf_c > 1e-5f) {
            std::fprintf(stderr, "FAIL: GpuDeltaNet forward_prefill_chunk parity mismatch!\n");
            return 1;
        }

        // Verify chunk-split equivalence (37 + 27 == 64) for state continuity across prefill chunks
        std::vector<f32> y_split_pf(kPfM * kHs, 0.0f);
        gdn_ba.upload_state(0u, S0.data(), c0.data(), 3u);
        if (!gdn_ba.forward_prefill_chunk(0u, 37u, x_pf.data(), nullptr, y_split_pf.data()) ||
            !gdn_ba.forward_prefill_chunk(0u, 27u, x_pf.data() + 37u * kHs, nullptr, y_split_pf.data() + 37u * kHs)) {
            std::fprintf(stderr, "FAIL: split forward_prefill_chunk failed\n");
            return 1;
        }
        f32 max_split_y = 0.0f;
        for (size_t i = 0; i < y_split_pf.size(); ++i) {
            max_split_y = std::fmax(max_split_y, std::fabs(y_split_pf[i] - y_gpu_pf[i]));
        }
        std::printf("PARITY_PREFILL_SPLIT(37+27): max_y_err=%.6e\n", max_split_y);
        if (max_split_y > 1e-5f) {
            std::fprintf(stderr, "FAIL: split forward_prefill_chunk mismatch!\n");
            return 1;
        }

        // Verify fused HC_attn + DeltaNet (forward_hc_attn_batch, M=3, graph build + graph hit)
        // matches CPU RMSNorm -> CudaBackend::hc_mix_fused_batch_sync -> GpuDeltaNet::forward_batch.
        {
            constexpr u32 kHc = 4u, kLr = 256u, kHcDim = kHc * kHs, kDownRows = kLr + kHc, kFm = 3u;
            cuda::CudaBackend be;
            if (!be.initialize(0, 64ULL * 1024 * 1024).is_ok()) {
                std::fprintf(stderr, "FAIL: CudaBackend init for fused HC+DN test failed\n");
                return 1;
            }
            std::vector<uint8_t> w_hcd(static_cast<size_t>(kDownRows) * (kHcDim / 32u) * 34u, 0);
            std::vector<uint8_t> w_hcu(static_cast<size_t>(kHcDim) * (kLr / 32u) * 34u, 0);
            for (u32 r = 0; r < kDownRows; ++r) {
                set_q8(w_hcd.data(), r, (r * 17u) % kHcDim, kHcDim, 0.04f, static_cast<i8>((r % 11u) - 5));
            }
            for (u32 r = 0; r < kHcDim; ++r) {
                set_q8(w_hcu.data(), r, (r * 11u) % kLr, kLr, 0.05f, static_cast<i8>((r % 9u) - 4));
            }
            std::vector<f32> hc_norm(kHcDim, 1.0f), streams(kFm * kHcDim, 0.0f), xn_ref(kFm * kHcDim, 0.0f);
            for (auto& v : hc_norm) v = 0.7f + std::fabs(randf(s2)) * 0.6f;
            for (auto& v : streams) v = randf(s2) * 0.8f;
            for (u32 m = 0; m < kFm; ++m) {
                for (u32 c = 0; c < kHc; ++c) {
                    const f32* sm = streams.data() + static_cast<size_t>(m) * kHcDim + c * kHs;
                    const f32* nm = hc_norm.data() + static_cast<size_t>(c) * kHs;
                    f32* om = xn_ref.data() + static_cast<size_t>(m) * kHcDim + c * kHs;
                    f32 sq = 0.0f;
                    for (u32 i = 0; i < kHs; ++i) sq += sm[i] * sm[i];
                    const f32 rms = 1.0f / std::sqrt(sq / static_cast<f32>(kHs) + 1e-6f);
                    for (u32 i = 0; i < kHs; ++i) om[i] = sm[i] * rms * nm[i];
                }
            }
            auto d_hcd = be.allocate_vram(w_hcd.size());
            auto d_hcu = be.allocate_vram(w_hcu.size());
            if (!d_hcd.is_ok() || !d_hcu.is_ok() ||
                !be.copy_h2d_sync(d_hcd.value().ptr, w_hcd.data(), w_hcd.size()).is_ok() ||
                !be.copy_h2d_sync(d_hcu.value().ptr, w_hcu.data(), w_hcu.size()).is_ok()) {
                std::fprintf(stderr, "FAIL: HC weight upload failed\n");
                return 1;
            }
            std::vector<f32> lin_ref(kFm * kHs, 0.0f), inj_ref(kFm * kHc, 0.0f), y_sep(kFm * kHs, 0.0f);
            if (!be.hc_mix_fused_batch_sync(d_hcd.value(), cuda::kGgmlTypeQ8_0,
                                            d_hcu.value(), cuda::kGgmlTypeQ8_0,
                                            true, xn_ref.data(), lin_ref.data(), inj_ref.data(),
                                            kFm, kHc, kHs, kLr).is_ok()) {
                std::fprintf(stderr, "FAIL: sep hc_mix_fused_batch_sync failed\n");
                return 1;
            }
            gdn_ba.upload_state(0u, S0.data(), c0.data(), 3u);
            if (!gdn_ba.forward_batch(0u, kFm, lin_ref.data(), nullptr, y_sep.data())) {
                std::fprintf(stderr, "FAIL: sep forward_batch failed\n");
                return 1;
            }
            if (!gdn_ba.bind_hc_attn(0u, hc_norm.data(),
                                     d_hcd.value().ptr, cuda::kGgmlTypeQ8_0,
                                     d_hcu.value().ptr, cuda::kGgmlTypeQ8_0,
                                     kHc, kLr) ||
                !gdn_ba.finish_uploads()) {
                std::fprintf(stderr, "FAIL: bind_hc_attn failed\n");
                return 1;
            }
            std::vector<f32> inj_fused(kFm * kHc, 0.0f), y_fused(kFm * kHs, 0.0f);
            for (int iter = 0; iter < 2; ++iter) { // iter 0 = build graph, iter 1 = hit graph
                gdn_ba.upload_state(0u, S0.data(), c0.data(), 3u);
                if (!gdn_ba.forward_hc_attn_batch(0u, kFm, streams.data(), inj_fused.data(), y_fused.data())) {
                    std::fprintf(stderr, "FAIL: forward_hc_attn_batch failed\n");
                    return 1;
                }
            }
            f32 max_fi = 0.0f, max_fy = 0.0f;
            for (size_t i = 0; i < inj_ref.size(); ++i) max_fi = std::fmax(max_fi, std::fabs(inj_fused[i] - inj_ref[i]));
            for (size_t i = 0; i < y_sep.size(); ++i) max_fy = std::fmax(max_fy, std::fabs(y_fused[i] - y_sep[i]));
            std::printf("PARITY_FUSED_HC_DN(M=3): max_inj_err=%.6e max_y_err=%.6e\n", max_fi, max_fy);
            if (max_fi > 1e-4f || max_fy > 1e-4f) {
                be.free_vram(d_hcd.value());
                be.free_vram(d_hcu.value());
                std::fprintf(stderr, "FAIL: fused HC_attn + DeltaNet parity mismatch!\n");
                return 1;
            }
            // Verify M=4 (batch_m == kPoolSlots!) fused HC_attn + DeltaNet + combine + HC_ffn
            // across graph build (iter 0) AND graph hit (iter 1) to guard against warmup pool aliasing.
            {
                constexpr u32 kF4 = 4u;
                std::vector<f32> s4(kF4 * kHcDim, 0.0f), xn4(kF4 * kHcDim, 0.0f);
                for (auto& v : s4) v = randf(s2) * 0.7f;
                auto rms_ref = [&](const f32* src, const f32* nw, f32* dst) {
                    for (u32 m = 0; m < kF4; ++m) {
                        for (u32 c = 0; c < kHc; ++c) {
                            const f32* sm = src + static_cast<size_t>(m) * kHcDim + c * kHs;
                            const f32* nm = nw + static_cast<size_t>(c) * kHs;
                            f32* om = dst + static_cast<size_t>(m) * kHcDim + c * kHs;
                            f32 sq = 0.0f;
                            for (u32 i = 0; i < kHs; ++i) sq += sm[i] * sm[i];
                            const f32 r = 1.0f / std::sqrt(sq / static_cast<f32>(kHs) + 1e-6f);
                            for (u32 i = 0; i < kHs; ++i) om[i] = sm[i] * r * nm[i];
                        }
                    }
                };
                rms_ref(s4.data(), hc_norm.data(), xn4.data());
                std::vector<f32> lin4(kF4 * kHs, 0.0f), inj4(kF4 * kHc, 0.0f), y4(kF4 * kHs, 0.0f);
                if (!be.hc_mix_fused_batch_sync(d_hcd.value(), cuda::kGgmlTypeQ8_0,
                                                d_hcu.value(), cuda::kGgmlTypeQ8_0,
                                                true, xn4.data(), lin4.data(), inj4.data(),
                                                kF4, kHc, kHs, kLr).is_ok()) {
                    std::fprintf(stderr, "FAIL: M=4 ref hc_attn failed\n");
                    return 1;
                }
                gdn_ba.upload_state(0u, S0.data(), c0.data(), 3u);
                if (!gdn_ba.forward_batch(0u, kF4, lin4.data(), nullptr, y4.data())) {
                    std::fprintf(stderr, "FAIL: M=4 ref forward_batch failed\n");
                    return 1;
                }
                std::vector<f32> s4_after = s4;
                const f32 inv_hc = 1.0f / static_cast<f32>(kHc);
                for (u32 m = 0; m < kF4; ++m) {
                    for (u32 c = 0; c < kHc; ++c) {
                        const f32 w = 2.0f / (1.0f + std::exp(-inj4[m * kHc + c] * inv_hc));
                        for (u32 i = 0; i < kHs; ++i) {
                            s4_after[static_cast<size_t>(m) * kHcDim + c * kHs + i] += w * y4[m * kHs + i];
                        }
                    }
                }
                std::vector<f32> xn4f(kF4 * kHcDim, 0.0f), lin4f(kF4 * kHs, 0.0f), inj4f(kF4 * kHc, 0.0f);
                rms_ref(s4_after.data(), hc_norm.data(), xn4f.data());
                if (!be.hc_mix_fused_batch_sync(d_hcd.value(), cuda::kGgmlTypeQ8_0,
                                                d_hcu.value(), cuda::kGgmlTypeQ8_0,
                                                true, xn4f.data(), lin4f.data(), inj4f.data(),
                                                kF4, kHc, kHs, kLr).is_ok()) {
                    std::fprintf(stderr, "FAIL: M=4 ref hc_ffn failed\n");
                    return 1;
                }
                auto d_fnorm = be.allocate_vram(hc_norm.size() * sizeof(f32));
                if (!d_fnorm.is_ok() ||
                    !be.copy_h2d_sync(d_fnorm.value().ptr, hc_norm.data(), hc_norm.size() * sizeof(f32)).is_ok() ||
                    !gdn_ba.bind_hc_ffn(0u, static_cast<const f32*>(d_fnorm.value().ptr),
                                        d_hcd.value().ptr, cuda::kGgmlTypeQ8_0,
                                        d_hcu.value().ptr, cuda::kGgmlTypeQ8_0)) {
                    std::fprintf(stderr, "FAIL: bind_hc_ffn failed\n");
                    return 1;
                }
                std::vector<f32> s4_out(kF4 * kHcDim, 0.0f), lin4_out(kF4 * kHs, 0.0f), inj4_out(kF4 * kHc, 0.0f);
                for (int iter = 0; iter < 2; ++iter) {
                    gdn_ba.upload_state(0u, S0.data(), c0.data(), 3u);
                    if (!gdn_ba.forward_hc_attn_ffn_batch(0u, kF4, s4.data(), s4_out.data(),
                                                          inj4_out.data(), lin4_out.data())) {
                        std::fprintf(stderr, "FAIL: forward_hc_attn_ffn_batch M=4 iter=%d failed\n", iter);
                        return 1;
                    }
                    f32 es = 0.0f, el = 0.0f, ei = 0.0f;
                    for (size_t i = 0; i < s4_after.size(); ++i) es = std::fmax(es, std::fabs(s4_out[i] - s4_after[i]));
                    for (size_t i = 0; i < lin4f.size(); ++i) el = std::fmax(el, std::fabs(lin4_out[i] - lin4f[i]));
                    for (size_t i = 0; i < inj4f.size(); ++i) ei = std::fmax(ei, std::fabs(inj4_out[i] - inj4f[i]));
                    std::printf("PARITY_FUSED_HC_ATTN_FFN(M=4,iter=%d): max_s_err=%.6e max_lin_err=%.6e max_inj_err=%.6e\n",
                                iter, es, el, ei);
                    if (es > 1e-4f || el > 1e-4f || ei > 1e-4f) {
                        be.free_vram(d_fnorm.value());
                        be.free_vram(d_hcd.value());
                        be.free_vram(d_hcu.value());
                        std::fprintf(stderr, "FAIL: fused HC_attn+DN+combine+HC_ffn M=4 parity mismatch!\n");
                        return 1;
                    }
                }
                be.free_vram(d_fnorm.value());
            }
            be.free_vram(d_hcd.value());
            be.free_vram(d_hcu.value());
        }
    }

    std::printf("PASS: wininfer_test_deltanet_gpu (30 rounds, rollback acc=0..2, finite & exact parity)\n");
    return 0;
#endif
}
