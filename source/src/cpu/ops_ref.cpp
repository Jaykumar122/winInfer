// Owner: Agent C (CPU TurboCore)

#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cpu/quant_types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace wininfer::cpu {

void rmsnorm_f32(const f32* x, const f32* weight, f32* y, u64 n, f32 eps) {
    if (n == 0) {
        return;
    }
    f64 sum_sq = 0.0;
    for (u64 i = 0; i < n; ++i) {
        const f64 v = static_cast<f64>(x[i]);
        sum_sq += v * v;
    }
    const f64 mean_sq = sum_sq / static_cast<f64>(n);
    const f32 inv_rms = static_cast<f32>(1.0 / std::sqrt(mean_sq + static_cast<f64>(eps)));

    if (weight != nullptr) {
        for (u64 i = 0; i < n; ++i) {
            y[i] = x[i] * inv_rms * weight[i];
        }
    } else {
        for (u64 i = 0; i < n; ++i) {
            y[i] = x[i] * inv_rms;
        }
    }
}

void softmax_f32(const f32* x, f32* y, u64 n) {
    if (n == 0) {
        return;
    }
    f32 max_val = -(std::numeric_limits<f32>::infinity)();
    for (u64 i = 0; i < n; ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }

    f64 sum = 0.0;
    for (u64 i = 0; i < n; ++i) {
        const f32 e = std::exp(x[i] - max_val);
        y[i] = e;
        sum += static_cast<f64>(e);
    }

    const f32 inv_sum = static_cast<f32>(1.0 / sum);
    for (u64 i = 0; i < n; ++i) {
        y[i] *= inv_sum;
    }
}

void silu_f32(const f32* x, f32* y, u64 n) {
    for (u64 i = 0; i < n; ++i) {
        const f32 v = x[i];
        y[i] = v / (1.0f + std::exp(-v));
    }
}

void swiglu_f32(const f32* gate, const f32* up, f32* y, u64 n) {
    for (u64 i = 0; i < n; ++i) {
        const f32 g = gate[i];
        const f32 s = g / (1.0f + std::exp(-g));
        y[i] = s * up[i];
    }
}

void rope_partial_f32(
    f32* data,
    u64 num_heads,
    u64 head_dim,
    u64 rot_dim,
    u64 pos,
    f32 theta_base,
    bool interleaved) {
    if (rot_dim == 0 || head_dim == 0 || num_heads == 0) {
        return;
    }
    const u64 active_rot = (std::min)(rot_dim, head_dim);
    const u64 half = active_rot / 2;
    const f64 pos_f = static_cast<f64>(pos);
    const f64 base_f = static_cast<f64>(theta_base);
    const f64 rot_f = static_cast<f64>(active_rot);

    for (u64 i = 0; i < half; ++i) {
        const f64 exponent = static_cast<f64>(2 * i) / rot_f;
        const f64 freq = 1.0 / std::pow(base_f, exponent);
        const f64 angle = pos_f * freq;
        const f32 c = static_cast<f32>(std::cos(angle));
        const f32 s = static_cast<f32>(std::sin(angle));

        for (u64 h = 0; h < num_heads; ++h) {
            f32* head_ptr = data + h * head_dim;
            if (!interleaved) {
                const f32 x0 = head_ptr[i];
                const f32 x1 = head_ptr[i + half];
                head_ptr[i]        = x0 * c - x1 * s;
                head_ptr[i + half] = x0 * s + x1 * c;
            } else {
                const f32 x0 = head_ptr[2 * i];
                const f32 x1 = head_ptr[2 * i + 1];
                head_ptr[2 * i]     = x0 * c - x1 * s;
                head_ptr[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

void gemv_f32(const f32* W, const f32* x, f32* y, u64 rows, u64 cols) {
    for (u64 r = 0; r < rows; ++r) {
        const f32* row = W + r * cols;
        f64 acc = 0.0;
        for (u64 c = 0; c < cols; ++c) {
            acc += static_cast<f64>(row[c]) * static_cast<f64>(x[c]);
        }
        y[r] = static_cast<f32>(acc);
    }
}

void gemm_f32(const f32* A, const f32* B, f32* C, u64 M, u64 N, u64 K) {
    for (u64 m = 0; m < M; ++m) {
        f32* c_row = C + m * N;
        for (u64 n = 0; n < N; ++n) {
            c_row[n] = 0.0f;
        }
        const f32* a_row = A + m * K;
        for (u64 k = 0; k < K; ++k) {
            const f32 a_mk = a_row[k];
            const f32* b_row = B + k * N;
            for (u64 n = 0; n < N; ++n) {
                c_row[n] += a_mk * b_row[n];
            }
        }
    }
}

f32 vec_dot_q8_0_f32_ref(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ8_0*>(vx);
    const u64 nb = n / kQK8_0;
    f32 total = 0.0f;
    for (u64 b = 0; b < nb; ++b) {
        const f32 d = fp16_to_fp32(blocks[b].d);
        const f32* yb = y + b * kQK8_0;
        f32 block_sum = 0.0f;
        for (u64 i = 0; i < kQK8_0; ++i) {
            block_sum += static_cast<f32>(blocks[b].qs[i]) * yb[i];
        }
        total += d * block_sum;
    }
    return total;
}

f32 vec_dot_q2_k_f32_ref(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ2_K*>(vx);
    const u64 nb = n / kQK_K;
    f32 total = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        const BlockQ2_K& blk = blocks[b];
        const f32 d = fp16_to_fp32(blk.d);
        const f32 dmin = fp16_to_fp32(blk.dmin);
        const f32* yb = y + b * kQK_K;
        const u8* q = blk.qs;
        u32 is = 0;
        u64 y_off = 0;

        for (u32 half = 0; half < 2; ++half) {
            for (u32 shift = 0; shift < 8; shift += 2) {
                {
                    const u8 sc = blk.scales[is++];
                    const f32 dl = d * static_cast<f32>(sc & 0x0Fu);
                    const f32 ml = dmin * static_cast<f32>(sc >> 4);
                    for (u32 l = 0; l < 16; ++l) {
                        total += (dl * static_cast<f32>((q[l] >> shift) & 3u) - ml) * yb[y_off++];
                    }
                }
                {
                    const u8 sc = blk.scales[is++];
                    const f32 dl = d * static_cast<f32>(sc & 0x0Fu);
                    const f32 ml = dmin * static_cast<f32>(sc >> 4);
                    for (u32 l = 16; l < 32; ++l) {
                        total += (dl * static_cast<f32>((q[l] >> shift) & 3u) - ml) * yb[y_off++];
                    }
                }
            }
            q += 32;
        }
    }
    return total;
}

f32 vec_dot_q3_k_f32_ref(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ3_K*>(vx);
    const u64 nb = n / kQK_K;
    f32 total = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        const BlockQ3_K& blk = blocks[b];
        const f32 d = fp16_to_fp32(blk.d);
        i8 sc[16]{};
        unpack_q3_k_scales(blk.scales, sc);

        const f32* yb = y + b * kQK_K;
        const u8* q = blk.qs;
        const u8* hm = blk.hmask;
        u32 is = 0;
        u32 m = 1u;
        u64 y_off = 0;

        for (u32 half = 0; half < 2; ++half) {
            for (u32 shift = 0; shift < 8; shift += 2) {
                const f32 dl0 = d * static_cast<f32>(sc[is++]);
                for (u32 l = 0; l < 16; ++l) {
                    const i32 q3 = static_cast<i32>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    total += dl0 * static_cast<f32>(q3) * yb[y_off++];
                }
                const f32 dl1 = d * static_cast<f32>(sc[is++]);
                for (u32 l = 16; l < 32; ++l) {
                    const i32 q3 = static_cast<i32>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    total += dl1 * static_cast<f32>(q3) * yb[y_off++];
                }
                m <<= 1;
            }
            q += 32;
        }
    }
    return total;
}

f32 vec_dot_q4_k_f32_ref(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ4_K*>(vx);
    const u64 nb = n / kQK_K;
    f32 total = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = blocks[b];
        const f32 d = fp16_to_fp32(blk.d);
        const f32 dmin = fp16_to_fp32(blk.dmin);

        u8 sc[8]{};
        u8 m[8]{};
        for (u32 j = 0; j < 4; ++j) {
            sc[j] = blk.scales[j] & 63u;
            m[j]  = blk.scales[j + 4] & 63u;
        }
        for (u32 j = 4; j < 8; ++j) {
            sc[j] = static_cast<u8>((blk.scales[j + 4] & 0x0Fu) | ((blk.scales[j - 4] >> 6) << 4));
            m[j]  = static_cast<u8>((blk.scales[j + 4] >> 4)    | ((blk.scales[j]     >> 6) << 4));
        }

        const f32* yb = y + b * kQK_K;
        const u8* q = blk.qs;
        u32 is = 0;
        for (u64 j = 0; j < kQK_K; j += 64) {
            const f32 d1 = d * static_cast<f32>(sc[is]);
            const f32 m1 = dmin * static_cast<f32>(m[is]);
            const f32 d2 = d * static_cast<f32>(sc[is + 1]);
            const f32 m2 = dmin * static_cast<f32>(m[is + 1]);

            for (u64 l = 0; l < 32; ++l) {
                const f32 q_lo = static_cast<f32>(q[l] & 0x0Fu);
                const f32 q_hi = static_cast<f32>(q[l] >> 4);
                total += (d1 * q_lo - m1) * yb[j + l];
                total += (d2 * q_hi - m2) * yb[j + 32 + l];
            }
            q += 32;
            is += 2;
        }
    }
    return total;
}

f32 vec_dot_q6_k_f32_ref(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockQ6_K*>(vx);
    const u64 nb = n / kQK_K;
    f32 total = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        const BlockQ6_K& blk = blocks[b];
        const f32 d = fp16_to_fp32(blk.d);
        const f32* yb = y + b * kQK_K;

        const u8* ql = blk.ql;
        const u8* qh = blk.qh;
        const i8* sc = blk.scales;

        for (u64 half = 0; half < kQK_K; half += 128) {
            for (u64 l = 0; l < 32; ++l) {
                const u64 is = l / 16;
                const i32 q1 = static_cast<i32>((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const i32 q2 = static_cast<i32>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const i32 q3 = static_cast<i32>((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const i32 q4 = static_cast<i32>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;

                total += d * static_cast<f32>(sc[is + 0]) * static_cast<f32>(q1) * yb[half + l +  0];
                total += d * static_cast<f32>(sc[is + 2]) * static_cast<f32>(q2) * yb[half + l + 32];
                total += d * static_cast<f32>(sc[is + 4]) * static_cast<f32>(q3) * yb[half + l + 64];
                total += d * static_cast<f32>(sc[is + 6]) * static_cast<f32>(q4) * yb[half + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return total;
}

f32 vec_dot_iq4_nl_f32_ref(const void* vx, const f32* y, u64 n) {
    const auto* blocks = static_cast<const BlockIQ4_NL*>(vx);
    const u64 nb = n / kQK4_NL;
    f32 total = 0.0f;

    for (u64 b = 0; b < nb; ++b) {
        const BlockIQ4_NL& blk = blocks[b];
        const f32 d = fp16_to_fp32(blk.d);
        const f32* yb = y + b * kQK4_NL;

        f32 block_sum = 0.0f;
        for (u64 j = 0; j < kQK4_NL / 2; ++j) {
            const u8 byte = blk.qs[j];
            const i8 v0 = kValuesIQ4NL[byte & 0x0Fu];
            const i8 v1 = kValuesIQ4NL[byte >> 4];
            block_sum += static_cast<f32>(v0) * yb[j];
            block_sum += static_cast<f32>(v1) * yb[j + 16];
        }
        total += d * block_sum;
    }
    return total;
}

}  // namespace wininfer::cpu
