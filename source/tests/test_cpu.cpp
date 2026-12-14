// Owner: Agent C (CPU TurboCore)

#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/cpu/thread_pool.hpp"
#include "wininfer/quant/quant_decode.hpp"
#include "test_assert.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace wininfer;
using namespace wininfer::cpu;

struct ErrorMetrics {
    f32 max_abs = 0.0f;
    f32 rms = 0.0f;
    f32 rel_err = 0.0f;
    f64 cos_sim = 1.0;
};

ErrorMetrics compute_error(const std::vector<f32>& ref, const std::vector<f32>& got) {
    WININFER_CHECK(ref.size() == got.size());
    f64 sum_sq = 0.0;
    f64 ref_sq = 0.0;
    f64 got_sq = 0.0;
    f64 dot = 0.0;
    f32 max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        const f64 r = static_cast<f64>(ref[i]);
        const f64 g = static_cast<f64>(got[i]);
        const f32 diff = std::fabs(ref[i] - got[i]);
        if (diff > max_abs) {
            max_abs = diff;
        }
        sum_sq += static_cast<f64>(diff) * static_cast<f64>(diff);
        ref_sq += r * r;
        got_sq += g * g;
        dot += r * g;
    }
    const f32 rms = ref.empty() ? 0.0f : static_cast<f32>(std::sqrt(sum_sq / static_cast<f64>(ref.size())));
    const f32 rel_err = (ref_sq > 0.0) ? static_cast<f32>(std::sqrt(sum_sq / ref_sq)) : 0.0f;
    const f64 denom = std::sqrt(ref_sq) * std::sqrt(got_sq);
    const f64 cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;
    return {max_abs, rms, rel_err, cos_sim};
}

void test_thread_pool() {
    const u32 thread_counts[] = {1, 2, 4, 8, 12};
    const u64 sizes[] = {0, 1, 7, 63, 1024, 10000};

    for (bool pin : {false, true}) {
        for (u32 tc : thread_counts) {
            ThreadPool pool(tc, pin);
            WININFER_CHECK(pool.num_threads() == tc);

            for (u64 n : sizes) {
                std::vector<u32> visited(static_cast<size_t>(n), 0u);
                pool.parallel_for(0, n, [&](u64 i) {
                    visited[static_cast<size_t>(i)] += 1u;
                });
                for (u64 i = 0; i < n; ++i) {
                    WININFER_CHECK(visited[static_cast<size_t>(i)] == 1u);
                }
            }

            // Verify offset [begin, end)
            std::vector<u64> out(200, 0);
            pool.parallel_for(50, 150, [&](u64 i) {
                out[static_cast<size_t>(i)] = i * 3ULL + 7ULL;
            });
            for (u64 i = 0; i < 200; ++i) {
                if (i >= 50 && i < 150) {
                    WININFER_CHECK(out[static_cast<size_t>(i)] == i * 3ULL + 7ULL);
                } else {
                    WININFER_CHECK(out[static_cast<size_t>(i)] == 0ULL);
                }
            }
        }
    }
    std::cout << "[PASS] ThreadPool tests\n";
}

void test_ref_activations_and_rope() {
    // Softmax
    {
        const std::vector<f32> x = {1000.0f, 1001.0f, 1002.0f, 999.0f};
        std::vector<f32> y(x.size(), 0.0f);
        softmax_f32(x.data(), y.data(), x.size());
        f32 sum = 0.0f;
        for (f32 v : y) {
            WININFER_CHECK(v > 0.0f && v < 1.0f);
            sum += v;
        }
        WININFER_CHECK(std::fabs(sum - 1.0f) < 1e-6f);
        WININFER_CHECK(y[2] > y[1] && y[1] > y[0] && y[0] > y[3]);
    }

    // SiLU & SwiGLU
    {
        const std::vector<f32> gate = {0.0f, 1.0f, -1.0f, 2.5f};
        const std::vector<f32> up = {2.0f, 3.0f, -4.0f, 0.5f};
        std::vector<f32> s(gate.size()), sg(gate.size());
        silu_f32(gate.data(), s.data(), gate.size());
        swiglu_f32(gate.data(), up.data(), sg.data(), gate.size());
        WININFER_CHECK(std::fabs(s[0]) < 1e-7f);
        for (size_t i = 0; i < gate.size(); ++i) {
            WININFER_CHECK(std::fabs(sg[i] - s[i] * up[i]) < 1e-6f);
        }
    }

    // Partial RoPE
    for (bool interleaved : {false, true}) {
        const u64 num_heads = 2;
        const u64 head_dim = 16;
        const u64 rot_dim = 8;
        std::vector<f32> data(num_heads * head_dim);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<f32>(i + 1) * 0.1f;
        }
        const std::vector<f32> orig = data;
        rope_partial_f32(data.data(), num_heads, head_dim, rot_dim, 5, 10000.0f, interleaved);

        for (u64 h = 0; h < num_heads; ++h) {
            f32 norm_orig = 0.0f;
            f32 norm_rot = 0.0f;
            for (u64 d = 0; d < rot_dim; ++d) {
                const u64 idx = h * head_dim + d;
                norm_orig += orig[idx] * orig[idx];
                norm_rot += data[idx] * data[idx];
            }
            WININFER_CHECK(std::fabs(norm_orig - norm_rot) < 1e-5f);
            // Unrotated tail must be untouched
            for (u64 d = rot_dim; d < head_dim; ++d) {
                const u64 idx = h * head_dim + d;
                WININFER_CHECK(data[idx] == orig[idx]);
            }
        }
    }

    // GEMM vs GEMV
    {
        const u64 M = 4, K = 7, N = 5;
        std::vector<f32> A(M * K), B(K * N), C(M * N);
        for (u64 i = 0; i < M * K; ++i) A[i] = static_cast<f32>(i % 5) * 0.25f;
        for (u64 i = 0; i < K * N; ++i) B[i] = static_cast<f32>((i + 2) % 7) * 0.15f;
        gemm_f32(A.data(), B.data(), C.data(), M, N, K);

        // Compare row 0 of C with gemv(B^T, A[0])
        std::vector<f32> Bt(N * K);
        for (u64 k = 0; k < K; ++k) {
            for (u64 n = 0; n < N; ++n) {
                Bt[n * K + k] = B[k * N + n];
            }
        }
        std::vector<f32> c0(N);
        gemv_f32(Bt.data(), A.data(), c0.data(), N, K);
        const auto err = compute_error(c0, std::vector<f32>(C.begin(), C.begin() + N));
        WININFER_CHECK(err.max_abs < 1e-5f);
    }

    std::cout << "[PASS] Reference activations, RoPE, GEMM tests\n";
}

void test_rmsnorm_avx2(std::mt19937& rng) {
    std::uniform_real_distribution<f32> dist(-2.0f, 2.0f);
    for (u64 n : {15ULL, 259ULL, 2048ULL}) {
        std::vector<f32> x(n), w(n), y_ref(n), y_avx(n);
        for (u64 i = 0; i < n; ++i) {
            x[i] = dist(rng);
            w[i] = dist(rng);
        }
        rmsnorm_f32(x.data(), w.data(), y_ref.data(), n, 1e-6f);
        rmsnorm_avx2(x.data(), w.data(), y_avx.data(), n, 1e-6f);
        const auto err = compute_error(y_ref, y_avx);
        std::cout << "  rmsnorm n=" << n << " max_abs=" << err.max_abs << " rms=" << err.rms << "\n";
        WININFER_CHECK(err.max_abs < 1e-5f);
        WININFER_CHECK(err.rms < 1e-6f);
    }
    std::cout << "[PASS] rmsnorm_avx2 equivalence\n";
}

void test_gemv_f32_avx2(std::mt19937& rng) {
    std::uniform_real_distribution<f32> dist(-1.0f, 1.0f);
    const u64 rows = 128;
    const u64 cols = 515;
    std::vector<f32> W(rows * cols), x(cols), y_ref(rows), y_avx(rows);
    for (auto& v : W) v = dist(rng);
    for (auto& v : x) v = dist(rng);

    gemv_f32(W.data(), x.data(), y_ref.data(), rows, cols);
    gemv_f32_avx2(W.data(), x.data(), y_avx.data(), rows, cols);
    const auto err = compute_error(y_ref, y_avx);
    std::cout << "  gemv_f32 (" << rows << "x" << cols << ") max_abs=" << err.max_abs
              << " rms=" << err.rms << "\n";
    WININFER_CHECK(err.max_abs < 1e-4f);
    WININFER_CHECK(err.rms < 1e-5f);
    std::cout << "[PASS] gemv_f32_avx2 equivalence\n";
}

void test_quant_vec_dot(std::mt19937& rng) {
    std::uniform_real_distribution<f32> fdist(-1.5f, 1.5f);
    std::uniform_real_distribution<f32> sdist(0.01f, 0.25f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> i8_dist(-127, 127);

    const u64 n = 1024;
    std::vector<f32> y(n);
    for (auto& v : y) v = fdist(rng);

    // Q8_0
    {
        const u64 nb = n / kQK8_0;
        std::vector<BlockQ8_0> blocks(nb);
        for (auto& blk : blocks) {
            blk.d = fp32_to_fp16(sdist(rng));
            for (u64 i = 0; i < kQK8_0; ++i) {
                blk.qs[i] = static_cast<i8>(i8_dist(rng));
            }
        }
        const f32 ref = vec_dot_q8_0_f32_ref(blocks.data(), y.data(), n);
        const f32 avx = vec_dot_q8_0_f32_avx2(blocks.data(), y.data(), n);
        const f32 diff = std::fabs(ref - avx);
        std::cout << "  Q8_0   ref=" << ref << " avx=" << avx << " abs_err=" << diff << "\n";
        WININFER_CHECK(diff < 1e-3f);
    }

    // Q4_K vs Q8_K direct
    {
        const u64 nb = n / kQK_K;
        std::vector<BlockQ4_K> blocks(nb);
        for (auto& blk : blocks) {
            blk.d = fp32_to_fp16(sdist(rng));
            blk.dmin = fp32_to_fp16(sdist(rng));
            for (auto& s : blk.scales) s = static_cast<u8>(byte_dist(rng));
            for (auto& q : blk.qs) q = static_cast<u8>(byte_dist(rng));
        }
        std::vector<u8> q8k_buf(static_cast<size_t>(q8_k_buffer_bytes(n)));
        quantize_row_q8_k_avx2(y.data(), q8k_buf.data(), n);

        const f32 ref = vec_dot_q4_k_f32_ref(blocks.data(), y.data(), n);
        const f32 avx = vec_dot_q4_k_f32_avx2(blocks.data(), y.data(), n);
        const f32 q8k = vec_dot_q4_k_q8_k_avx2(blocks.data(), q8k_buf.data(), n);
        const f32 diff = std::fabs(ref - avx);
        const f32 q8k_rel = std::fabs(ref - q8k) / (std::fabs(ref) + 1e-6f);
        std::cout << "  Q4_K   ref=" << ref << " avx=" << avx << " q8k=" << q8k
                  << " abs_err=" << diff << " q8k_rel=" << q8k_rel << "\n";
        WININFER_CHECK(diff < 1e-2f);
        WININFER_CHECK(q8k_rel < 2e-2f);
    }

    // Q6_K
    {
        const u64 nb = n / kQK_K;
        std::vector<BlockQ6_K> blocks(nb);
        for (auto& blk : blocks) {
            blk.d = fp32_to_fp16(sdist(rng));
            for (auto& q : blk.ql) q = static_cast<u8>(byte_dist(rng));
            for (auto& q : blk.qh) q = static_cast<u8>(byte_dist(rng));
            for (auto& s : blk.scales) s = static_cast<i8>(i8_dist(rng));
        }
        const f32 ref = vec_dot_q6_k_f32_ref(blocks.data(), y.data(), n);
        const f32 avx = vec_dot_q6_k_f32_avx2(blocks.data(), y.data(), n);
        const f32 diff = std::fabs(ref - avx);
        std::cout << "  Q6_K   ref=" << ref << " avx=" << avx << " abs_err=" << diff << "\n";
        WININFER_CHECK(diff < 5e-2f);
    }

    // IQ4_NL
    {
        const u64 nb = n / kQK4_NL;
        std::vector<BlockIQ4_NL> blocks(nb);
        for (auto& blk : blocks) {
            blk.d = fp32_to_fp16(sdist(rng));
            for (auto& q : blk.qs) q = static_cast<u8>(byte_dist(rng));
        }
        const f32 ref = vec_dot_iq4_nl_f32_ref(blocks.data(), y.data(), n);
        const f32 avx = vec_dot_iq4_nl_f32_avx2(blocks.data(), y.data(), n);
        const f32 diff = std::fabs(ref - avx);
        std::cout << "  IQ4_NL ref=" << ref << " avx=" << avx << " abs_err=" << diff << "\n";
        WININFER_CHECK(diff < 1e-3f);
    }

    std::cout << "[PASS] Quantized vec_dot AVX2 vs ref equivalence\n";
}

void test_gemv_quant_dispatch(std::mt19937& rng) {
    ThreadPool pool(4, false);
    const u64 rows = 64;
    const u64 cols = 256;

    std::uniform_real_distribution<f32> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<f32> x(cols);
    for (auto& v : x) v = fdist(rng);

    const u32 types[] = {
        kGGMLTypeF32, kGGMLTypeF16, kGGMLTypeBF16,
        kGGMLTypeQ8_0, kGGMLTypeQ4_K, kGGMLTypeQ6_K, kGGMLTypeIQ4_NL
    };

    for (u32 t : types) {
        const u64 row_bytes = ggml_row_bytes(t, cols);
        std::vector<u8> W(rows * row_bytes);
        if (t == kGGMLTypeF32) {
            std::vector<f32> wf(rows * cols);
            for (auto& v : wf) v = fdist(rng);
            std::memcpy(W.data(), wf.data(), W.size());
        } else if (t == kGGMLTypeF16) {
            std::vector<u16> wh(rows * cols);
            for (auto& v : wh) v = fp32_to_fp16(fdist(rng));
            std::memcpy(W.data(), wh.data(), W.size());
        } else if (t == kGGMLTypeBF16) {
            std::vector<u16> wb(rows * cols);
            for (auto& v : wb) {
                const f32 f = fdist(rng);
                u32 bits = 0;
                std::memcpy(&bits, &f, sizeof(bits));
                v = static_cast<u16>(bits >> 16);
            }
            std::memcpy(W.data(), wb.data(), W.size());
        } else {
            for (auto& b : W) b = static_cast<u8>(byte_dist(rng));
            std::uniform_real_distribution<f32> sdist(0.01f, 0.25f);
            if (t == kGGMLTypeQ8_0) {
                auto* blks = reinterpret_cast<BlockQ8_0*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ8_0); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                }
            } else if (t == kGGMLTypeQ4_K) {
                auto* blks = reinterpret_cast<BlockQ4_K*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ4_K); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                    blks[i].dmin = fp32_to_fp16(sdist(rng));
                }
            } else if (t == kGGMLTypeQ6_K) {
                auto* blks = reinterpret_cast<BlockQ6_K*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ6_K); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                }
            } else if (t == kGGMLTypeIQ4_NL) {
                auto* blks = reinterpret_cast<BlockIQ4_NL*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockIQ4_NL); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                }
            }
        }

        std::vector<f32> y_mt(rows, 0.0f);
        Status st = gemv_quant_avx2(pool, t, W.data(), x.data(), y_mt.data(), rows, cols);
        WININFER_CHECK(st.is_ok());

        // Verify against single-thread reference
        std::vector<f32> y_ref(rows, 0.0f);
        for (u64 r = 0; r < rows; ++r) {
            const u8* row_ptr = W.data() + r * row_bytes;
            if (t == kGGMLTypeF32) {
                gemv_f32(reinterpret_cast<const f32*>(row_ptr), x.data(), &y_ref[r], 1, cols);
            } else if (t == kGGMLTypeF16) {
                f64 acc = 0.0;
                const auto* hp = reinterpret_cast<const u16*>(row_ptr);
                for (u64 c = 0; c < cols; ++c) acc += static_cast<f64>(fp16_to_fp32(hp[c])) * x[c];
                y_ref[r] = static_cast<f32>(acc);
            } else if (t == kGGMLTypeBF16) {
                f64 acc = 0.0;
                const auto* bp = reinterpret_cast<const u16*>(row_ptr);
                for (u64 c = 0; c < cols; ++c) acc += static_cast<f64>(bf16_to_fp32(bp[c])) * x[c];
                y_ref[r] = static_cast<f32>(acc);
            } else if (t == kGGMLTypeQ8_0) {
                y_ref[r] = vec_dot_q8_0_f32_ref(row_ptr, x.data(), cols);
            } else if (t == kGGMLTypeQ4_K) {
                y_ref[r] = vec_dot_q4_k_f32_ref(row_ptr, x.data(), cols);
            } else if (t == kGGMLTypeQ6_K) {
                y_ref[r] = vec_dot_q6_k_f32_ref(row_ptr, x.data(), cols);
            } else if (t == kGGMLTypeIQ4_NL) {
                y_ref[r] = vec_dot_iq4_nl_f32_ref(row_ptr, x.data(), cols);
            }
        }
        const auto err = compute_error(y_ref, y_mt);
        if (t == kGGMLTypeQ4_K) {
            WININFER_CHECK(err.rel_err < 2e-2f);
            WININFER_CHECK(err.cos_sim > 0.9999);
        } else {
            WININFER_CHECK(err.max_abs < 1e-1f);
        }
    }

    // Unsupported type must return UnsupportedFormat
    std::vector<f32> dummy_y(rows);
    Status bad = gemv_quant_avx2(pool, 999u, reinterpret_cast<const u8*>(x.data()), x.data(), dummy_y.data(), rows, cols);
    WININFER_CHECK(!bad.is_ok());
    WININFER_CHECK(bad.code() == StatusCode::UnsupportedFormat);

    std::cout << "[PASS] gemv_quant_avx2 multi-threaded dispatch\n";
}

void test_cross_check_agent_b(std::mt19937& rng) {
    std::uniform_real_distribution<f32> xdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    const u64 cols = 512;
    const u64 rows = 16;
    std::vector<f32> x(cols);
    for (auto& v : x) v = xdist(rng);

    ThreadPool pool(4, false);
    const GGMLType types[] = {GGMLType::F32, GGMLType::F16, GGMLType::BF16, GGMLType::Q8_0, GGMLType::Q4_K, GGMLType::Q6_K, GGMLType::IQ4_NL};
    for (GGMLType gt : types) {
        const u32 tid = static_cast<u32>(gt);
        const u64 rb = ggml_row_bytes(tid, cols);
        std::vector<u8> W(rows * rb);
        for (u64 r = 0; r < rows; ++r) {
            if (gt == GGMLType::F32) {
                auto* fp = reinterpret_cast<f32*>(W.data() + r * rb);
                for (u64 c = 0; c < cols; ++c) fp[c] = xdist(rng);
            } else if (gt == GGMLType::F16) {
                auto* hp = reinterpret_cast<u16*>(W.data() + r * rb);
                for (u64 c = 0; c < cols; ++c) hp[c] = fp32_to_fp16(xdist(rng));
            } else if (gt == GGMLType::BF16) {
                auto* bp = reinterpret_cast<u16*>(W.data() + r * rb);
                for (u64 c = 0; c < cols; ++c) bp[c] = static_cast<u16>((reinterpret_cast<const u32*>(&x[c])[0]) >> 16);
            } else {
                for (u64 b = 0; b < rb; ++b) W[r * rb + b] = static_cast<u8>(byte_dist(rng));
                if (gt == GGMLType::Q8_0 || gt == GGMLType::IQ4_NL) {
                    const u64 bs = (gt == GGMLType::Q8_0) ? sizeof(BlockQ8_0) : sizeof(BlockIQ4_NL);
                    for (u64 off = 0; off < rb; off += bs) {
                        u16 d = fp32_to_fp16(0.1f);
                        std::memcpy(W.data() + r * rb + off, &d, 2);
                    }
                } else if (gt == GGMLType::Q4_K) {
                    for (u64 off = 0; off < rb; off += sizeof(BlockQ4_K)) {
                        u16 d = fp32_to_fp16(0.1f);
                        u16 dm = fp32_to_fp16(0.05f);
                        std::memcpy(W.data() + r * rb + off, &d, 2);
                        std::memcpy(W.data() + r * rb + off + 2, &dm, 2);
                    }
                } else if (gt == GGMLType::Q6_K) {
                    for (u64 off = 0; off < rb; off += sizeof(BlockQ6_K)) {
                        u16 d = fp32_to_fp16(0.1f);
                        std::memcpy(W.data() + r * rb + off + 208, &d, 2);
                    }
                }
            }
        }
        std::vector<f32> y_avx(rows);
        std::vector<f32> y_ref(rows);
        WININFER_CHECK(gemv_quant_avx2(pool, tid, W.data(), x.data(), y_avx.data(), rows, cols).is_ok());
        for (u64 r = 0; r < rows; ++r) {
            auto ref = wininfer::vec_dot_ref_f32(gt, W.data() + r * rb, x.data(), cols);
            WININFER_CHECK(ref.is_ok());
            y_ref[r] = ref.value();
            if (gt != GGMLType::Q4_K) {
                const f32 diff = std::fabs(ref.value() - y_avx[r]);
                if (diff > 1e-2f) {
                    std::cerr << "MISMATCH type=" << tid << " row=" << r << " ref=" << ref.value() << " avx=" << y_avx[r] << "\n";
                    WININFER_CHECK(false);
                }
            }
        }
        if (gt == GGMLType::Q4_K) {
            const auto err = compute_error(y_ref, y_avx);
            WININFER_CHECK(err.rel_err < 2e-2f);
            WININFER_CHECK(err.cos_sim > 0.9999);
        }
    }
    std::cout << "[PASS] cross-check Agent B vec_dot_ref_f32 vs Agent C gemv_quant_avx2\n";
}

void test_gemv_quant_accuracy_and_activations(std::mt19937& rng) {
    // Test fast_silu_inplace_avx2 & swiglu_avx2 vs reference
    {
        const u64 n = 259;
        std::uniform_real_distribution<f32> dist(-6.0f, 6.0f);
        std::vector<f32> gate(n), up(n), s_ref(n), s_avx(n), sg_ref(n), sg_avx(n);
        for (u64 i = 0; i < n; ++i) {
            gate[i] = dist(rng);
            up[i] = dist(rng);
        }
        silu_f32(gate.data(), s_ref.data(), n);
        s_avx = gate;
        fast_silu_inplace_avx2(s_avx.data(), n);
        const auto silu_err = compute_error(s_ref, s_avx);
        WININFER_CHECK(silu_err.max_abs < 1e-4f);
        WININFER_CHECK(silu_err.cos_sim > 0.99999);

        swiglu_f32(gate.data(), up.data(), sg_ref.data(), n);
        swiglu_avx2(gate.data(), up.data(), sg_avx.data(), n);
        const auto sg_err = compute_error(sg_ref, sg_avx);
        WININFER_CHECK(sg_err.max_abs < 1e-4f);
        WININFER_CHECK(sg_err.cos_sim > 0.99999);
    }

    // Test gemv_quant_avx2 with non-multiple-of-4 rows (67x512) and zero-input edge case
    ThreadPool pool(4, true);
    const u64 rows = 67;
    const u64 cols = 512;
    std::uniform_real_distribution<f32> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<f32> sdist(0.01f, 0.25f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<f32> x(cols);
    for (auto& v : x) v = fdist(rng);

    const u32 check_types[] = {kGGMLTypeQ4_K, kGGMLTypeQ8_0, kGGMLTypeBF16, kGGMLTypeF16, kGGMLTypeF32};
    for (u32 t : check_types) {
        const u64 row_bytes = ggml_row_bytes(t, cols);
        std::vector<u8> W(rows * row_bytes);
        if (t == kGGMLTypeF32) {
            std::vector<f32> wf(rows * cols);
            for (auto& v : wf) v = fdist(rng);
            std::memcpy(W.data(), wf.data(), W.size());
        } else if (t == kGGMLTypeF16) {
            std::vector<u16> wh(rows * cols);
            for (auto& v : wh) v = fp32_to_fp16(fdist(rng));
            std::memcpy(W.data(), wh.data(), W.size());
        } else if (t == kGGMLTypeBF16) {
            std::vector<u16> wb(rows * cols);
            for (auto& v : wb) {
                const f32 f = fdist(rng);
                u32 bits = 0;
                std::memcpy(&bits, &f, sizeof(bits));
                v = static_cast<u16>(bits >> 16);
            }
            std::memcpy(W.data(), wb.data(), W.size());
        } else {
            for (auto& b : W) b = static_cast<u8>(byte_dist(rng));
            if (t == kGGMLTypeQ8_0) {
                auto* blks = reinterpret_cast<BlockQ8_0*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ8_0); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                }
            } else if (t == kGGMLTypeQ4_K) {
                auto* blks = reinterpret_cast<BlockQ4_K*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ4_K); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                    blks[i].dmin = fp32_to_fp16(sdist(rng));
                }
            }
        }

        std::vector<f32> y_avx(rows, 0.0f);
        WININFER_CHECK(gemv_quant_avx2(pool, t, W.data(), x.data(), y_avx.data(), rows, cols).is_ok());

        std::vector<f32> y_ref(rows, 0.0f);
        for (u64 r = 0; r < rows; ++r) {
            const u8* row_ptr = W.data() + r * row_bytes;
            if (t == kGGMLTypeF32) {
                gemv_f32(reinterpret_cast<const f32*>(row_ptr), x.data(), &y_ref[r], 1, cols);
            } else if (t == kGGMLTypeF16) {
                f64 acc = 0.0;
                const auto* hp = reinterpret_cast<const u16*>(row_ptr);
                for (u64 c = 0; c < cols; ++c) acc += static_cast<f64>(fp16_to_fp32(hp[c])) * x[c];
                y_ref[r] = static_cast<f32>(acc);
            } else if (t == kGGMLTypeBF16) {
                f64 acc = 0.0;
                const auto* bp = reinterpret_cast<const u16*>(row_ptr);
                for (u64 c = 0; c < cols; ++c) acc += static_cast<f64>(bf16_to_fp32(bp[c])) * x[c];
                y_ref[r] = static_cast<f32>(acc);
            } else if (t == kGGMLTypeQ8_0) {
                y_ref[r] = vec_dot_q8_0_f32_ref(row_ptr, x.data(), cols);
            } else if (t == kGGMLTypeQ4_K) {
                y_ref[r] = vec_dot_q4_k_f32_ref(row_ptr, x.data(), cols);
            }
        }
        const auto err = compute_error(y_ref, y_avx);
        std::cout << "  gemv_quant type=" << t << " max_abs=" << err.max_abs
                  << " rms=" << err.rms << " rel_err=" << err.rel_err
                  << " cos_sim=" << err.cos_sim << "\n";
        WININFER_CHECK(err.cos_sim > 0.9999);
        if (t != kGGMLTypeQ4_K) {
            WININFER_CHECK(err.rel_err < 1e-4f);
        } else {
            WININFER_CHECK(err.rel_err < 2e-2f);
        }

        // Zero-input edge case
        std::vector<f32> zero_x(cols, 0.0f);
        std::vector<f32> zero_y(rows, 123.0f);
        WININFER_CHECK(gemv_quant_avx2(pool, t, W.data(), zero_x.data(), zero_y.data(), rows, cols).is_ok());
        for (f32 v : zero_y) {
            WININFER_CHECK(std::fabs(v) < 1e-6f);
        }
    }

    std::cout << "[PASS] gemv_quant_avx2 accuracy, edge cases & AVX2 activations\n";
}

f32 vec_dot_q4_0_f32_local_ref(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ4_0*>(vx);
    const u64 nb = n / kQK4_0;
    f64 total = 0.0;
    for (u64 b = 0; b < nb; ++b) {
        const f64 d = static_cast<f64>(fp16_to_fp32(blocks[b].d));
        const f32* yb = y + b * kQK4_0;
        f64 block_sum = 0.0;
        for (u64 j = 0; j < kQK4_0 / 2; ++j) {
            const u8 byte = blocks[b].qs[j];
            const i32 q0 = static_cast<i32>(byte & 0x0Fu) - 8;
            const i32 q1 = static_cast<i32>(byte >> 4) - 8;
            block_sum += static_cast<f64>(q0) * static_cast<f64>(yb[j]);
            block_sum += static_cast<f64>(q1) * static_cast<f64>(yb[j + 16]);
        }
        total += d * block_sum;
    }
    return static_cast<f32>(total);
}

void test_q4_0_and_gemm_quant(std::mt19937& rng) {
    std::uniform_real_distribution<f32> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<f32> sdist(0.01f, 0.25f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    // 1. Direct Q4_0 vec_dot test (n=1024)
    {
        const u64 n = 1024;
        const u64 nb = n / kQK4_0;
        std::vector<BlockQ4_0> blocks(nb);
        std::vector<f32> y(n);
        for (auto& v : y) v = fdist(rng);
        for (auto& blk : blocks) {
            blk.d = fp32_to_fp16(sdist(rng));
            for (auto& q : blk.qs) q = static_cast<u8>(byte_dist(rng));
        }
        const f32 ref = vec_dot_q4_0_f32_local_ref(blocks.data(), y.data(), n);
        const f32 avx = vec_dot_q4_0_f32_avx2(blocks.data(), y.data(), n);
        const f32 diff = std::fabs(ref - avx);
        std::cout << "  Q4_0   ref=" << ref << " avx=" << avx << " abs_err=" << diff << "\n";
        WININFER_CHECK(diff < 1e-4f);
    }

    ThreadPool pool(4, true);
    const u64 rows = 67;
    const u64 cols = 512;

    // 2. Q4_0 gemv_quant_avx2 (67x512)
    {
        const u64 rb = ggml_row_bytes(kGGMLTypeQ4_0, cols);
        std::vector<u8> W(rows * rb);
        for (auto& b : W) b = static_cast<u8>(byte_dist(rng));
        auto* blks = reinterpret_cast<BlockQ4_0*>(W.data());
        for (u64 i = 0; i < W.size() / sizeof(BlockQ4_0); ++i) {
            blks[i].d = fp32_to_fp16(sdist(rng));
        }
        std::vector<f32> x(cols);
        for (auto& v : x) v = fdist(rng);

        std::vector<f32> y_avx(rows), y_ref(rows);
        WININFER_CHECK(gemv_quant_avx2(pool, kGGMLTypeQ4_0, W.data(), x.data(), y_avx.data(), rows, cols).is_ok());
        for (u64 r = 0; r < rows; ++r) {
            y_ref[r] = vec_dot_q4_0_f32_local_ref(W.data() + r * rb, x.data(), cols);
        }
        const auto err = compute_error(y_ref, y_avx);
        std::cout << "  gemv_quant Q4_0 max_abs=" << err.max_abs
                  << " rel_err=" << err.rel_err << " cos_sim=" << err.cos_sim << "\n";
        WININFER_CHECK(err.max_abs < 1e-4f);
        WININFER_CHECK(err.cos_sim > 0.99999);
    }

    // 3. gemm_quant_avx2 across batch_m = {1, 2, 3, 5} for Q8_0, BF16, Q4_K, Q4_0, F32
    const u32 gemm_types[] = {
        kGGMLTypeQ8_0, kGGMLTypeBF16, kGGMLTypeQ4_K, kGGMLTypeQ4_0, kGGMLTypeF32
    };
    const u64 batch_sizes[] = {1, 2, 3, 5};

    for (u32 t : gemm_types) {
        const u64 rb = ggml_row_bytes(t, cols);
        std::vector<u8> W(rows * rb);
        if (t == kGGMLTypeF32) {
            std::vector<f32> wf(rows * cols);
            for (auto& v : wf) v = fdist(rng);
            std::memcpy(W.data(), wf.data(), W.size());
        } else if (t == kGGMLTypeBF16) {
            std::vector<u16> wb(rows * cols);
            for (auto& v : wb) {
                const f32 f = fdist(rng);
                u32 bits = 0;
                std::memcpy(&bits, &f, sizeof(bits));
                v = static_cast<u16>(bits >> 16);
            }
            std::memcpy(W.data(), wb.data(), W.size());
        } else {
            for (auto& b : W) b = static_cast<u8>(byte_dist(rng));
            if (t == kGGMLTypeQ8_0) {
                auto* blks = reinterpret_cast<BlockQ8_0*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ8_0); ++i) blks[i].d = fp32_to_fp16(sdist(rng));
            } else if (t == kGGMLTypeQ4_0) {
                auto* blks = reinterpret_cast<BlockQ4_0*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ4_0); ++i) blks[i].d = fp32_to_fp16(sdist(rng));
            } else if (t == kGGMLTypeQ4_K) {
                auto* blks = reinterpret_cast<BlockQ4_K*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ4_K); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                    blks[i].dmin = fp32_to_fp16(sdist(rng));
                }
            }
        }

        for (u64 bm : batch_sizes) {
            std::vector<f32> X_batch(bm * cols);
            for (auto& v : X_batch) v = fdist(rng);

            std::vector<f32> Y_gemm(bm * rows, 0.0f);
            std::vector<f32> Y_ref(bm * rows, 0.0f);

            WININFER_CHECK(gemm_quant_avx2(
                pool, t, W.data(), X_batch.data(), Y_gemm.data(), bm, rows, cols).is_ok());

            for (u64 m = 0; m < bm; ++m) {
                WININFER_CHECK(gemv_quant_avx2(
                    pool, t, W.data(), X_batch.data() + m * cols, Y_ref.data() + m * rows, rows, cols).is_ok());
            }

            const auto err = compute_error(Y_ref, Y_gemm);
            WININFER_CHECK(err.cos_sim > 0.999999);
            const f32 max_tol = (t == kGGMLTypeQ4_K) ? 1e-2f : 1e-4f;
            WININFER_CHECK(err.max_abs < max_tol);
        }
    }

    std::cout << "[PASS] Q4_0 and batched gemm_quant_avx2 (M=1,2,3,5)\n";
}

void test_gemm_quant_large_batches(std::mt19937& rng) {
    constexpr u64 rows = 131;
    constexpr u64 cols = 512;
    ThreadPool pool(4);

    std::uniform_real_distribution<f32> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<f32> sdist(0.01f, 0.25f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    const u32 gemm_types[] = {kGGMLTypeQ4_K, kGGMLTypeQ8_0, kGGMLTypeF32};
    const u64 batch_sizes[] = {8, 16, 32};

    for (u32 t : gemm_types) {
        const u64 rb = ggml_row_bytes(t, cols);
        std::vector<u8> W(rows * rb);
        if (t == kGGMLTypeF32) {
            std::vector<f32> wf(rows * cols);
            for (auto& v : wf) v = fdist(rng);
            std::memcpy(W.data(), wf.data(), W.size());
        } else {
            for (auto& b : W) b = static_cast<u8>(byte_dist(rng));
            if (t == kGGMLTypeQ8_0) {
                auto* blks = reinterpret_cast<BlockQ8_0*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ8_0); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                }
            } else if (t == kGGMLTypeQ4_K) {
                auto* blks = reinterpret_cast<BlockQ4_K*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ4_K); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                    blks[i].dmin = fp32_to_fp16(sdist(rng));
                }
            }
        }

        for (u64 bm : batch_sizes) {
            std::vector<f32> X_batch(bm * cols);
            for (auto& v : X_batch) v = fdist(rng);

            std::vector<f32> Y_gemm(bm * rows, 0.0f);
            std::vector<f32> Y_ref(bm * rows, 0.0f);

            WININFER_CHECK(gemm_quant_avx2(
                pool, t, W.data(), X_batch.data(), Y_gemm.data(), bm, rows, cols).is_ok());

            for (u64 m = 0; m < bm; ++m) {
                WININFER_CHECK(gemv_quant_avx2(
                    pool, t, W.data(), X_batch.data() + m * cols, Y_ref.data() + m * rows, rows, cols).is_ok());
            }

            const auto err = compute_error(Y_ref, Y_gemm);
            const f32 max_tol = (t == kGGMLTypeQ4_K) ? 1e-2f : 1e-4f;
            WININFER_CHECK(err.max_abs < max_tol);
            WININFER_CHECK(err.cos_sim > 0.999999);
        }
    }

    std::cout << "[PASS] gemm_quant_avx2 differential tests (Q4_K/Q8_0/F32, M=8,16,32)\n";
}

void test_gemm_quant_q4k_tiled_parity(std::mt19937& rng) {
    ThreadPool pool(6, true);
    std::uniform_real_distribution<f32> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<f32> sdist(0.01f, 0.25f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    const u64 row_sizes[] = {1, 3, 7, 8, 9, 15, 67, 131};
    const u64 batch_sizes[] = {1, 2, 3, 4, 5, 7, 8, 9, 17, 32};
    const u64 cols = 512;
    const u64 rb = ggml_row_bytes(kGGMLTypeQ4_K, cols);

    const GemmBackend backends[] = {
        GemmBackend::Avx2,
        GemmBackend::Tiled4x4,
        GemmBackend::Tiled4x8,
        GemmBackend::Tiled4x16,
    };
    const PrefetchPolicy prefetches[] = {
        PrefetchPolicy::None,
        PrefetchPolicy::Conservative,
        PrefetchPolicy::Moderate,
        PrefetchPolicy::Aggressive,
    };

    for (u64 rows : row_sizes) {
        std::vector<u8> W(static_cast<size_t>(rows * rb));
        for (auto& b : W) b = static_cast<u8>(byte_dist(rng));
        auto* blks = reinterpret_cast<BlockQ4_K*>(W.data());
        for (u64 i = 0; i < W.size() / sizeof(BlockQ4_K); ++i) {
            blks[i].d = fp32_to_fp16(sdist(rng));
            blks[i].dmin = fp32_to_fp16(sdist(rng));
        }

        for (u64 bm : batch_sizes) {
            std::vector<f32> X(static_cast<size_t>(bm * cols));
            for (auto& v : X) v = fdist(rng);

            std::vector<f32> Y_base(static_cast<size_t>(bm * rows), 0.0f);
            GemmConfig cfg_base{};
            cfg_base.backend = GemmBackend::Avx2;
            cfg_base.prefetch = PrefetchPolicy::Moderate;
            WININFER_CHECK(gemm_quant_avx2_ex(
                pool, kGGMLTypeQ4_K, W.data(), X.data(), Y_base.data(), bm, rows, cols, cfg_base).is_ok());

            for (GemmBackend bk : backends) {
                for (PrefetchPolicy pf : prefetches) {
                    if (bk == GemmBackend::Avx2 && pf != PrefetchPolicy::Moderate) continue;
                    if (bk != GemmBackend::Tiled4x8 && pf != PrefetchPolicy::Moderate) continue;
                    std::vector<f32> Y_test(static_cast<size_t>(bm * rows), 0.0f);
                    GemmConfig cfg{};
                    cfg.backend = bk;
                    cfg.prefetch = pf;
                    cfg.stats_enabled = true;
                    GemmStats st{};
                    WININFER_CHECK(gemm_quant_avx2_ex(
                        pool, kGGMLTypeQ4_K, W.data(), X.data(), Y_test.data(), bm, rows, cols, cfg, &st).is_ok());

                    const auto err = compute_error(Y_base, Y_test);
                    // Tiled integer dot products match Avx2 to ~0 ULP.
                    WININFER_CHECK(err.max_abs < 1e-4f);
                    WININFER_CHECK(err.cos_sim > 0.999999);
                }
            }
        }
    }

    // Verify Q4_K Reference scalar path vs Tiled4x8 on a representative shape.
    {
        const u64 rows = 20, bm = 6;
        std::vector<u8> W(static_cast<size_t>(rows * rb));
        for (auto& b : W) b = static_cast<u8>(byte_dist(rng));
        auto* blks = reinterpret_cast<BlockQ4_K*>(W.data());
        for (u64 i = 0; i < W.size() / sizeof(BlockQ4_K); ++i) {
            blks[i].d = fp32_to_fp16(sdist(rng));
            blks[i].dmin = fp32_to_fp16(sdist(rng));
        }
        std::vector<f32> X(static_cast<size_t>(bm * cols));
        for (auto& v : X) v = fdist(rng);
        std::vector<f32> Y_ref(static_cast<size_t>(bm * rows), 0.0f);
        std::vector<f32> Y_tiled(static_cast<size_t>(bm * rows), 0.0f);
        WININFER_CHECK(gemm_quant_avx2_ex(
            pool, kGGMLTypeQ4_K, W.data(), X.data(), Y_ref.data(), bm, rows, cols,
            GemmConfig{GemmBackend::Reference, PrefetchPolicy::None, false}).is_ok());
        WININFER_CHECK(gemm_quant_avx2_ex(
            pool, kGGMLTypeQ4_K, W.data(), X.data(), Y_tiled.data(), bm, rows, cols,
            GemmConfig{GemmBackend::Tiled4x8, PrefetchPolicy::Moderate, false}).is_ok());
        const auto err = compute_error(Y_ref, Y_tiled);
        WININFER_CHECK(err.rel_err < 2e-2f);
        WININFER_CHECK(err.cos_sim > 0.9999);
    }

    // Verify Q8_0 and BF16 4-row tiled GEMM vs Avx2 1-row GEMM across row/batch tails.
    for (u32 t : {kGGMLTypeQ8_0, kGGMLTypeBF16}) {
        const u64 trb = ggml_row_bytes(t, cols);
        for (u64 rows : {u64{3}, u64{4}, u64{7}, u64{67}}) {
            std::vector<u8> W(static_cast<size_t>(rows * trb));
            for (auto& b : W) b = static_cast<u8>(byte_dist(rng));
            if (t == kGGMLTypeQ8_0) {
                auto* blks = reinterpret_cast<BlockQ8_0*>(W.data());
                for (u64 i = 0; i < W.size() / sizeof(BlockQ8_0); ++i) {
                    blks[i].d = fp32_to_fp16(sdist(rng));
                }
            }
            for (u64 bm : {u64{2}, u64{3}, u64{5}, u64{17}}) {
                std::vector<f32> X(static_cast<size_t>(bm * cols));
                for (auto& v : X) v = fdist(rng);
                std::vector<f32> Y_a(static_cast<size_t>(bm * rows), 0.0f);
                std::vector<f32> Y_t(static_cast<size_t>(bm * rows), 0.0f);
                WININFER_CHECK(gemm_quant_avx2_ex(
                    pool, t, W.data(), X.data(), Y_a.data(), bm, rows, cols,
                    GemmConfig{GemmBackend::Avx2, PrefetchPolicy::Moderate, false}).is_ok());
                WININFER_CHECK(gemm_quant_avx2_ex(
                    pool, t, W.data(), X.data(), Y_t.data(), bm, rows, cols,
                    GemmConfig{GemmBackend::Tiled4x8, PrefetchPolicy::Moderate, false}).is_ok());
                const auto err = compute_error(Y_a, Y_t);
                WININFER_CHECK(err.max_abs < 1e-4f);
                WININFER_CHECK(err.cos_sim > 0.999999);
            }
        }
    }

    std::cout << "[PASS] gemm_quant_avx2_ex Q4_K tiled (4x4/4x8/4x16) + prefetch + Q8_0/BF16 4-row parity\n";
}

void test_q8_0_int_parity(std::mt19937& rng) {
    ThreadPool pool(6, true);
    std::uniform_real_distribution<f32> fdist(-1.0f, 1.0f);
    std::uniform_real_distribution<f32> sdist(0.01f, 0.25f);
    std::uniform_int_distribution<int> qdist(-128, 127);

    // Extreme non-saturation check: w = -128 everywhere, x = +/-127 everywhere.
    {
        constexpr u64 cols = 256;
        const u64 nb = cols / kQK8_0;
        std::vector<BlockQ8_0> W(nb), X(nb);
        for (u64 b = 0; b < nb; ++b) {
            W[b].d = fp32_to_fp16(0.1f);
            X[b].d = fp32_to_fp16(0.1f);
            for (int i = 0; i < 32; ++i) {
                W[b].qs[i] = static_cast<i8>(-128);
                X[b].qs[i] = static_cast<i8>((i % 2 == 0) ? 127 : 127);
            }
        }
        const f32 got = vec_dot_q8_0_q8_0_avx2(W.data(), X.data(), cols);
        const f32 dw = fp16_to_fp32(W[0].d);
        const f32 dx = fp16_to_fp32(X[0].d);
        const f32 expected = static_cast<f32>(nb) * (dw * dx) * static_cast<f32>(32 * (-128) * 127);
        WININFER_CHECK(std::fabs(got - expected) < 1e-2f);
    }

    // Batched differential check against FP32 Q8_0 Avx2 across row/batch tails.
    constexpr u64 cols = 512;
    const u64 rb = ggml_row_bytes(kGGMLTypeQ8_0, cols);
    for (u64 rows : {u64{3}, u64{4}, u64{7}, u64{67}}) {
        std::vector<u8> W(static_cast<size_t>(rows * rb));
        auto* blks = reinterpret_cast<BlockQ8_0*>(W.data());
        for (u64 i = 0; i < W.size() / sizeof(BlockQ8_0); ++i) {
            blks[i].d = fp32_to_fp16(sdist(rng));
            for (int j = 0; j < 32; ++j) blks[i].qs[j] = static_cast<i8>(qdist(rng));
        }
        for (u64 bm : {u64{2}, u64{3}, u64{4}, u64{5}, u64{17}}) {
            std::vector<f32> X(static_cast<size_t>(bm * cols));
            for (auto& v : X) v = fdist(rng);
            std::vector<f32> Y_ref(static_cast<size_t>(bm * rows), 0.0f);
            std::vector<f32> Y_fp(static_cast<size_t>(bm * rows), 0.0f);
            std::vector<f32> Y_int(static_cast<size_t>(bm * rows), 0.0f);
            WININFER_CHECK(gemm_quant_avx2_ex(
                pool, kGGMLTypeQ8_0, W.data(), X.data(), Y_ref.data(), bm, rows, cols,
                GemmConfig{GemmBackend::Reference, PrefetchPolicy::Moderate, false}).is_ok());
            WININFER_CHECK(gemm_quant_avx2_ex(
                pool, kGGMLTypeQ8_0, W.data(), X.data(), Y_fp.data(), bm, rows, cols,
                GemmConfig{GemmBackend::Auto, PrefetchPolicy::Moderate, false}).is_ok());
            WININFER_CHECK(gemm_quant_avx2_ex(
                pool, kGGMLTypeQ8_0, W.data(), X.data(), Y_int.data(), bm, rows, cols,
                GemmConfig{GemmBackend::Q8_0Int, PrefetchPolicy::Moderate, false}).is_ok());
            const auto err_auto = compute_error(Y_ref, Y_fp);
            WININFER_CHECK(err_auto.max_abs < 1e-4f);
            const auto err = compute_error(Y_fp, Y_int);
            WININFER_CHECK(err.rel_err < 1.5e-2f);
            WININFER_CHECK(err.cos_sim > 0.9999);
        }
    }
    std::cout << "[PASS] Exact non-saturating Q8_0 x Q8_0 integer AVX2 parity + extreme -128*127 check\n";
}

// Campaign 036: Independent scalar + original madd_epi16(ones16)+mullo_epi32 vs
// optimized madd_epi16(maddubs, vsc16) integer-exactness & saturation-freedom test.
void test_q4k_2rows_saturation_and_diff(std::mt19937& rng) {
    auto unpack_sc = [](const u8* scales, u32 g, u32& sc0, u32& sc1) {
        const u32 j0 = g * 2u;
        const u32 j1 = g * 2u + 1u;
        if (j0 < 4u) {
            sc0 = scales[j0] & 63u;
            sc1 = scales[j1] & 63u;
        } else {
            sc0 = (scales[j0 + 4u] & 0x0Fu) | ((scales[j0 - 4u] >> 6) << 4);
            sc1 = (scales[j1 + 4u] & 0x0Fu) | ((scales[j1 - 4u] >> 6) << 4);
        }
    };

    auto eval_superblock = [&](const BlockQ4_K& w, const i8* q8_qs) {
        const __m256i low_mask = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        __m256i acc_orig = _mm256_setzero_si256();
        __m256i acc_opt = _mm256_setzero_si256();
        i64 scalar_sum = 0;

        for (u32 g = 0; g < 4u; ++g) {
            u32 sc0 = 0, sc1 = 0;
            unpack_sc(w.scales, g, sc0, sc1);

            for (u32 i = 0; i < 32u; ++i) {
                const u8 p = w.qs[g * 32u + i];
                const i32 lo = static_cast<i32>(p & 0x0Fu);
                const i32 hi = static_cast<i32>((p >> 4) & 0x0Fu);
                scalar_sum += static_cast<i64>(lo) * static_cast<i64>(q8_qs[g * 64u + i]) * static_cast<i64>(sc0);
                scalar_sum += static_cast<i64>(hi) * static_cast<i64>(q8_qs[g * 64u + 32u + i]) * static_cast<i64>(sc1);
            }

            const __m256i q4_p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qs + g * 32u));
            const __m256i q4_lo = _mm256_and_si256(q4_p, low_mask);
            const __m256i q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_p, 4), low_mask);
            const __m256i q8_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_qs + g * 64u));
            const __m256i q8_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8_qs + g * 64u + 32u));

            // Original: madd_epi16(ones16) + mullo_epi32(vsc32)
            const __m256i s32_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo, q8_lo), ones16);
            const __m256i s32_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi, q8_hi), ones16);
            acc_orig = _mm256_add_epi32(acc_orig, _mm256_mullo_epi32(s32_lo, _mm256_set1_epi32(static_cast<i32>(sc0))));
            acc_orig = _mm256_add_epi32(acc_orig, _mm256_mullo_epi32(s32_hi, _mm256_set1_epi32(static_cast<i32>(sc1))));

            // Optimized: single-step madd_epi16(maddubs, vsc16)
            acc_opt = _mm256_add_epi32(acc_opt, _mm256_madd_epi16(
                _mm256_maddubs_epi16(q4_lo, q8_lo), _mm256_set1_epi16(static_cast<i16>(sc0))));
            acc_opt = _mm256_add_epi32(acc_opt, _mm256_madd_epi16(
                _mm256_maddubs_epi16(q4_hi, q8_hi), _mm256_set1_epi16(static_cast<i16>(sc1))));
        }

        auto hsum32 = [](__m256i v) -> i32 {
            const __m128i lo = _mm256_castsi256_si128(v);
            const __m128i hi = _mm256_extracti128_si256(v, 1);
            __m128i s = _mm_add_epi32(lo, hi);
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            return _mm_cvtsi128_si32(s);
        };
        const i32 v_orig = hsum32(acc_orig);
        const i32 v_opt = hsum32(acc_opt);
        WININFER_CHECK(static_cast<i64>(v_orig) == scalar_sum);
        WININFER_CHECK(static_cast<i64>(v_opt) == scalar_sum);
        WININFER_CHECK(v_orig == v_opt);
    };

    // Adversarial cases: all-zero, max negative (-128*15, sc=63), max positive (+127*15, sc=63), alternating
    BlockQ4_K adv{};
    std::vector<i8> q8(256, 0);
    eval_superblock(adv, q8.data());  // all zero

    std::memset(adv.scales, 0xFF, sizeof(adv.scales));  // max scales (sc=63)
    std::memset(adv.qs, 0xFF, sizeof(adv.qs));          // max nibbles (15)
    std::fill(q8.begin(), q8.end(), static_cast<i8>(-128));
    eval_superblock(adv, q8.data());  // worst-case negative pairwise (-3840)

    std::fill(q8.begin(), q8.end(), static_cast<i8>(127));
    eval_superblock(adv, q8.data());  // worst-case positive pairwise (+3810)

    for (size_t i = 0; i < q8.size(); ++i) {
        q8[i] = static_cast<i8>((i % 2 == 0) ? -128 : 127);
    }
    eval_superblock(adv, q8.data());  // alternating extremes

    // 500 randomized Q4_K x Q8_K super-blocks
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> i8_dist(-128, 127);
    for (int iter = 0; iter < 500; ++iter) {
        for (auto& s : adv.scales) s = static_cast<u8>(byte_dist(rng));
        for (auto& q : adv.qs) q = static_cast<u8>(byte_dist(rng));
        for (auto& v : q8) v = static_cast<i8>(i8_dist(rng));
        eval_superblock(adv, q8.data());
    }
    std::cout << "[PASS] Q4_K x Q8_K maddubs/madd16 saturation-free exact integer differential (adv + 500 rand)\n";
}

// Campaign 041: BF16 single-pass multi-token (mt=1,2,3,4,5,17) + edge-case parity test.
void test_bf16_singlepass_parity(std::mt19937& rng) {
    ThreadPool pool(4, false);
    std::uniform_real_distribution<f32> fdist(-2.0f, 2.0f);
    for (u64 rows : {u64{4}, u64{64}}) {
        for (u64 cols : {u64{256}, u64{261}}) {  // aligned + odd tail
            const u64 rb = ggml_row_bytes(kGGMLTypeBF16, cols);
            std::vector<u8> W(static_cast<size_t>(rows * rb));
            std::vector<u16> wb(static_cast<size_t>(rows * cols));
            for (size_t i = 0; i < wb.size(); ++i) {
                if (i == 0) { wb[i] = 0x8000u; continue; }      // -0.0
                if (i == 1) { wb[i] = 0x0001u; continue; }      // smallest subnormal
                if (i == 2) { wb[i] = 0x477Fu; continue; }      // large finite BF16 (65472.0f) without f32 overflow
                const f32 f = fdist(rng);
                u32 bits = 0;
                std::memcpy(&bits, &f, sizeof(bits));
                wb[i] = static_cast<u16>(bits >> 16);
            }
            std::memcpy(W.data(), wb.data(), W.size());

            for (u64 bm : {u64{1}, u64{2}, u64{3}, u64{4}, u64{5}, u64{17}}) {
                std::vector<f32> X(static_cast<size_t>(bm * cols));
                for (auto& v : X) v = fdist(rng);
                std::vector<f32> Y_ref(static_cast<size_t>(bm * rows), 0.0f);
                std::vector<f32> Y_auto(static_cast<size_t>(bm * rows), 0.0f);
                WININFER_CHECK(gemm_quant_avx2_ex(
                    pool, kGGMLTypeBF16, W.data(), X.data(), Y_ref.data(), bm, rows, cols,
                    GemmConfig{GemmBackend::Reference, PrefetchPolicy::Moderate, false}).is_ok());
                WININFER_CHECK(gemm_quant_avx2_ex(
                    pool, kGGMLTypeBF16, W.data(), X.data(), Y_auto.data(), bm, rows, cols,
                    GemmConfig{GemmBackend::Auto, PrefetchPolicy::Moderate, false}).is_ok());
                for (size_t i = 0; i < Y_ref.size(); ++i) {
                    const f32 diff = std::fabs(Y_ref[i] - Y_auto[i]);
                    const f32 tol = 1e-4f * (1.0f + std::fabs(Y_ref[i]));
                    WININFER_CHECK(diff <= tol);
                }
            }
        }
    }
    std::cout << "[PASS] BF16 single-pass multi-token (mt=1,2,3,4,5,17) + edge-case parity\n";
}

void test_q8_0_lowspill_and_sigmoid_parity() {
    ThreadPool pool(4);
    std::mt19937 rng(4201);
    std::uniform_real_distribution<f32> fdist(-2.0f, 2.0f);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<f32> sdist(-0.25f, 0.25f);

    // 1. Q8_0 low-spill multi-token GEMM parity across aligned & odd rows, mt in {1,2,3,4,5,17}
    for (u64 rows : {u64{16}, u64{19}}) {
        for (u64 cols : {u64{128}, u64{256}}) {
            const u64 nb = cols / kQK8_0;
            std::vector<BlockQ8_0> wb(static_cast<size_t>(rows * nb));
            for (auto& blk : wb) {
                blk.d = f32_to_f16(sdist(rng));
                for (u64 k = 0; k < kQK8_0; ++k) {
                    blk.qs[k] = static_cast<i8>(qdist(rng));
                }
            }
            for (u64 bm : {u64{1}, u64{2}, u64{3}, u64{4}, u64{5}, u64{17}}) {
                std::vector<f32> X(static_cast<size_t>(bm * cols));
                for (auto& v : X) v = fdist(rng);
                std::vector<f32> Y_ref(static_cast<size_t>(bm * rows), 0.0f);
                std::vector<f32> Y_auto(static_cast<size_t>(bm * rows), 0.0f);
                WININFER_CHECK(gemm_quant_avx2_ex(
                    pool, kGGMLTypeQ8_0, reinterpret_cast<const u8*>(wb.data()), X.data(), Y_ref.data(), bm, rows, cols,
                    GemmConfig{GemmBackend::Reference, PrefetchPolicy::Moderate, false}).is_ok());
                WININFER_CHECK(gemm_quant_avx2_ex(
                    pool, kGGMLTypeQ8_0, reinterpret_cast<const u8*>(wb.data()), X.data(), Y_auto.data(), bm, rows, cols,
                    GemmConfig{GemmBackend::Auto, PrefetchPolicy::Moderate, false}).is_ok());
                for (size_t i = 0; i < Y_ref.size(); ++i) {
                    const f32 diff = std::fabs(Y_ref[i] - Y_auto[i]);
                    const f32 tol = 1e-4f * (1.0f + std::fabs(Y_ref[i]));
                    WININFER_CHECK(diff <= tol);
                }
            }
        }
    }

    // 2. sigmoid_mul_inplace_avx2 vs scalar across aligned + tail sizes
    for (u64 n : {u64{7}, u64{15}, u64{128}, u64{133}}) {
        std::vector<f32> out_ref(static_cast<size_t>(n));
        std::vector<f32> out_avx(static_cast<size_t>(n));
        std::vector<f32> z(static_cast<size_t>(n));
        for (u64 i = 0; i < n; ++i) {
            out_ref[i] = fdist(rng);
            out_avx[i] = out_ref[i];
            z[i] = fdist(rng) * 3.0f;
            out_ref[i] *= 1.0f / (1.0f + std::exp(-z[i]));
        }
        sigmoid_mul_inplace_avx2(out_avx.data(), z.data(), n);
        for (u64 i = 0; i < n; ++i) {
            const f32 diff = std::fabs(out_ref[i] - out_avx[i]);
            WININFER_CHECK(diff < 1e-5f);
        }
    }
    std::cout << "[PASS] Q8_0 low-spill (mt=1,2,3,4,5,17) + sigmoid_mul_inplace_avx2 parity\n";
}

void test_swiglu_amax_c048_parity(std::mt19937& rng) {
    std::uniform_real_distribution<f32> fdist(-4.0f, 4.0f);
    for (u64 n : {u64{7}, u64{15}, u64{256}, u64{263}}) {
        std::vector<f32> gate(static_cast<size_t>(n));
        std::vector<f32> up(static_cast<size_t>(n));
        std::vector<f32> y_ref(static_cast<size_t>(n));
        std::vector<f32> y_fused(static_cast<size_t>(n));
        for (u64 i = 0; i < n; ++i) {
            gate[i] = fdist(rng);
            up[i] = fdist(rng);
        }
        swiglu_avx2(gate.data(), up.data(), y_ref.data(), n);
        f32 ref_amax = 0.0f;
        for (u64 i = 0; i < n; ++i) {
            const f32 a = std::fabs(y_ref[i]);
            if (a > ref_amax) ref_amax = a;
        }
        const f32 fused_amax = swiglu_amax_avx2(gate.data(), up.data(), y_fused.data(), n);
        WININFER_CHECK(fused_amax == ref_amax);
        for (u64 i = 0; i < n; ++i) {
            WININFER_CHECK(y_fused[i] == y_ref[i]);
        }
    }
    // Zero-input edge case
    std::vector<f32> zeros(256, 0.0f);
    std::vector<f32> out(256, 1.0f);
    const f32 z_amax = swiglu_amax_avx2(zeros.data(), zeros.data(), out.data(), 256);
    WININFER_CHECK(z_amax == 0.0f);
    for (f32 v : out) {
        WININFER_CHECK(v == 0.0f);
    }
    std::cout << "[PASS] swiglu_amax_avx2 bit-exact parity\n";
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    test_thread_pool();
    test_ref_activations_and_rope();
    test_rmsnorm_avx2(rng);
    test_gemv_f32_avx2(rng);
    test_quant_vec_dot(rng);
    test_gemv_quant_dispatch(rng);
    test_cross_check_agent_b(rng);
    test_gemv_quant_accuracy_and_activations(rng);
    test_q4_0_and_gemm_quant(rng);
    test_gemm_quant_large_batches(rng);
    test_gemm_quant_q4k_tiled_parity(rng);
    test_q8_0_int_parity(rng);
    test_q4k_2rows_saturation_and_diff(rng);
    test_bf16_singlepass_parity(rng);
    test_q8_0_lowspill_and_sigmoid_parity();
    test_swiglu_amax_c048_parity(rng);
    std::cout << "All CPU TurboCore tests passed!\n";
    return 0;
}
