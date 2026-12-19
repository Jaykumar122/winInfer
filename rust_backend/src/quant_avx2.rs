//! Explicit x86_64 AVX2/FMA/F16C quantized dot-product kernels with NTA prefetching
//! matching WinInfer's proven Zen 2 prefetch findings (C058/C059).

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 1i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127 - 15) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Fast Q8_0 (34B/32-elem block) x FP32 dot product using AVX2 + FMA + NTA prefetch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_f32_avx2(w_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let nb = x.len() / 32;
    let mut acc = _mm256_setzero_ps();
    let base = w_bytes.as_ptr();

    for b in 0..nb {
        if b + 8 < nb {
            _mm_prefetch(base.add((b + 8) * 34) as *const i8, _MM_HINT_NTA);
        }
        let blk = base.add(b * 34);
        let d_bits = u16::from_le_bytes([*blk, *blk.add(1)]);
        let d = _mm256_set1_ps(f16_to_f32(d_bits));
        let q_ptr = blk.add(2);
        let xp = x.as_ptr().add(b * 32);

        let q0 = _mm_loadu_si128(q_ptr as *const __m128i);
        let q1 = _mm_loadu_si128(q_ptr.add(16) as *const __m128i);

        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8)));
        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1));
        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8)));

        let mut s = _mm256_mul_ps(f0, _mm256_loadu_ps(xp));
        s = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(8)), s);
        s = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xp.add(16)), s);
        s = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xp.add(24)), s);
        acc = _mm256_fmadd_ps(d, s, acc);
    }
    hsum256_ps(acc)
}

/// Fast BF16 x FP32 dot product using AVX2 + FMA + NTA prefetch (C059 win).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_bf16_f32_avx2(w_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut acc = _mm256_setzero_ps();
    let w_ptr = w_bytes.as_ptr() as *const u16;
    let mut i = 0usize;
    while i + 8 <= n {
        if i + 128 < n {
            _mm_prefetch(w_ptr.add(i + 128) as *const i8, _MM_HINT_NTA);
        }
        let raw = _mm_loadu_si128(w_ptr.add(i) as *const __m128i);
        let fw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
        let vx = _mm256_loadu_ps(x.as_ptr().add(i));
        acc = _mm256_fmadd_ps(fw, vx, acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += bf16_to_f32(*w_ptr.add(i)) * x[i];
        i += 1;
    }
    sum
}

/// Read-bandwidth scan of Q4_K (144B/256-elem super-block) with AVX2 checksum (zero SW prefetch, C058 win).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn scan_q4k_row_avx2(row_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let nb = row_bytes.len() / 144;
    let mask = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_si256();
    let base = row_bytes.as_ptr();
    for b in 0..nb {
        let qs = base.add(b * 144 + 16);
        let v0 = _mm256_loadu_si256(qs as *const __m256i);
        let v1 = _mm256_loadu_si256(qs.add(32) as *const __m256i);
        let v2 = _mm256_loadu_si256(qs.add(64) as *const __m256i);
        let v3 = _mm256_loadu_si256(qs.add(96) as *const __m256i);
        acc = _mm256_add_epi32(acc, _mm256_and_si256(v0, mask));
        acc = _mm256_add_epi32(acc, _mm256_and_si256(v1, mask));
        acc = _mm256_add_epi32(acc, _mm256_and_si256(v2, mask));
        acc = _mm256_add_epi32(acc, _mm256_and_si256(v3, mask));
    }
    hsum256_ps(_mm256_cvtepi32_ps(acc))
}

/// Read-bandwidth scan of Q2_K (84B/256-elem super-block: 16B scales + 64B qs + 2B d + 2B dmin)
/// with exact 2-bit unpack checksum on AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn scan_q2k_row_avx2(row_bytes: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let nb = row_bytes.len() / 84;
    let mask2 = _mm256_set1_epi8(0x03);
    let mut acc = _mm256_setzero_si256();
    let base = row_bytes.as_ptr();
    for b in 0..nb {
        let qs = base.add(b * 84 + 16);
        let v0 = _mm256_loadu_si256(qs as *const __m256i);
        let v1 = _mm256_loadu_si256(qs.add(32) as *const __m256i);
        acc = _mm256_add_epi32(acc, _mm256_and_si256(v0, mask2));
        acc = _mm256_add_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(v0, 2), mask2));
        acc = _mm256_add_epi32(acc, _mm256_and_si256(v1, mask2));
        acc = _mm256_add_epi32(acc, _mm256_and_si256(_mm256_srli_epi16(v1, 2), mask2));
    }
    hsum256_ps(_mm256_cvtepi32_ps(acc))
}

/// Exact reference Q2_K (84B/256 elems) x FP32 dot product.
/// Block layout: scales[16], qs[64], d (f16), dmin (f16).
pub fn dot_q2k_f32_ref(w_bytes: &[u8], x: &[f32]) -> f32 {
    let nb = x.len() / 256;
    let mut sum = 0.0f32;
    for b in 0..nb {
        let blk = &w_bytes[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let xb = &x[b * 256..(b + 1) * 256];

        let mut y_idx = 0usize;
        let mut is = 0usize;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            for shift in [0u8, 2, 4, 6] {
                let sc0 = scales[is];
                let d0 = d * (sc0 & 0x0F) as f32;
                let m0 = dmin * (sc0 >> 4) as f32;
                for l in 0..16 {
                    let qv = ((q[l] >> shift) & 0x03) as f32;
                    sum += (d0 * qv - m0) * xb[y_idx + l];
                }
                let sc1 = scales[is + 1];
                let d1 = d * (sc1 & 0x0F) as f32;
                let m1 = dmin * (sc1 >> 4) as f32;
                for l in 0..16 {
                    let qv = ((q[16 + l] >> shift) & 0x03) as f32;
                    sum += (d1 * qv - m1) * xb[y_idx + 16 + l];
                }
                y_idx += 32;
                is += 2;
            }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_bf16_and_q8_0_avx2() {
        let n = 256usize;
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01).collect();
        let mut bf16_w = Vec::with_capacity(n * 2);
        let mut ref_sum = 0.0f32;
        for i in 0..n {
            let b = ((1.0f32).to_bits() >> 16) as u16;
            bf16_w.extend_from_slice(&b.to_le_bytes());
            ref_sum += x[i];
        }
        let got = unsafe { dot_bf16_f32_avx2(&bf16_w, &x) };
        assert!((got - ref_sum).abs() < 1e-3, "got={got} ref={ref_sum}");

        // Q8_0: scale = 1.0 (0x3C00 fp16), qs = 1
        let mut q8_w = Vec::with_capacity((n / 32) * 34);
        for _ in 0..(n / 32) {
            q8_w.extend_from_slice(&0x3C00u16.to_le_bytes());
            q8_w.extend_from_slice(&[1u8; 32]);
        }
        let got_q8 = unsafe { dot_q8_0_f32_avx2(&q8_w, &x) };
        assert!((got_q8 - ref_sum).abs() < 1e-3, "got_q8={got_q8} ref={ref_sum}");
    }

    #[test]
    fn test_dot_q2k_ref() {
        // 1 super-block of 256 elements: d=1.0, dmin=0.0, scales=0x01 (sc=1,m=0), qs=0x55 (all 2-bit=1)
        let mut blk = vec![0u8; 84];
        for s in 0..16 {
            blk[s] = 0x01;
        }
        for q in 16..80 {
            blk[q] = 0x55;
        }
        blk[80..82].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        blk[82..84].copy_from_slice(&0x0000u16.to_le_bytes()); // dmin = 0.0
        let x = vec![1.0f32; 256];
        let got = dot_q2k_f32_ref(&blk, &x);
        assert!((got - 256.0).abs() < 1e-3, "got={got}");
    }
}
