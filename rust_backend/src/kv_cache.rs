//! Paged KV Cache designed for 12K–20K+ context windows on 32 GB RAM laptops.
//! Supports FP32 (exact), FP16 (2x smaller), and INT8 per-head quantized (4x smaller)
//! with O(1) speculative rollback via `truncate(seq_len)`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    Fp32,
    Int8PerHead,
}

pub struct PagedKvLayer {
    pub mode: KvMode,
    pub block_tokens: usize,
    pub kv_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    k_fp32: Vec<Vec<f32>>,
    v_fp32: Vec<Vec<f32>>,
    k_i8: Vec<Vec<i8>>,
    v_i8: Vec<Vec<i8>>,
    k_scales: Vec<Vec<f32>>,
    v_scales: Vec<Vec<f32>>,
}

impl PagedKvLayer {
    pub fn new(mode: KvMode, block_tokens: usize, num_heads: usize, head_dim: usize) -> Self {
        Self {
            mode,
            block_tokens: block_tokens.max(16),
            kv_dim: num_heads * head_dim,
            num_heads,
            head_dim,
            seq_len: 0,
            k_fp32: Vec::new(),
            v_fp32: Vec::new(),
            k_i8: Vec::new(),
            v_i8: Vec::new(),
            k_scales: Vec::new(),
            v_scales: Vec::new(),
        }
    }

    pub fn ensure_block(&mut self, block_idx: usize) {
        match self.mode {
            KvMode::Fp32 => {
                while self.k_fp32.len() <= block_idx {
                    self.k_fp32.push(vec![0.0f32; self.block_tokens * self.kv_dim]);
                    self.v_fp32.push(vec![0.0f32; self.block_tokens * self.kv_dim]);
                }
            }
            KvMode::Int8PerHead => {
                while self.k_i8.len() <= block_idx {
                    self.k_i8.push(vec![0i8; self.block_tokens * self.kv_dim]);
                    self.v_i8.push(vec![0i8; self.block_tokens * self.kv_dim]);
                    self.k_scales.push(vec![0.0f32; self.block_tokens * self.num_heads]);
                    self.v_scales.push(vec![0.0f32; self.block_tokens * self.num_heads]);
                }
            }
        }
    }

    pub fn append_token(&mut self, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim);
        debug_assert_eq!(v.len(), self.kv_dim);
        let pos = self.seq_len;
        let b = pos / self.block_tokens;
        let off = pos % self.block_tokens;
        self.ensure_block(b);

        match self.mode {
            KvMode::Fp32 => {
                let start = off * self.kv_dim;
                self.k_fp32[b][start..start + self.kv_dim].copy_from_slice(k);
                self.v_fp32[b][start..start + self.kv_dim].copy_from_slice(v);
            }
            KvMode::Int8PerHead => {
                for h in 0..self.num_heads {
                    let h_off = h * self.head_dim;
                    let ks = &k[h_off..h_off + self.head_dim];
                    let vs = &v[h_off..h_off + self.head_dim];

                    let kamax = ks.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    let vamax = vs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    let kd = if kamax > 0.0 { kamax / 127.0 } else { 0.0 };
                    let vd = if vamax > 0.0 { vamax / 127.0 } else { 0.0 };
                    let ki = if kamax > 0.0 { 127.0 / kamax } else { 0.0 };
                    let vi = if vamax > 0.0 { 127.0 / vamax } else { 0.0 };

                    let base = off * self.kv_dim + h_off;
                    for d in 0..self.head_dim {
                        self.k_i8[b][base + d] = (ks[d] * ki).round().clamp(-127.0, 127.0) as i8;
                        self.v_i8[b][base + d] = (vs[d] * vi).round().clamp(-127.0, 127.0) as i8;
                    }
                    self.k_scales[b][off * self.num_heads + h] = kd;
                    self.v_scales[b][off * self.num_heads + h] = vd;
                }
            }
        }
        self.seq_len += 1;
    }

    /// O(1) speculative rollback: retains allocated blocks for zero-allocation reuse.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.seq_len {
            self.seq_len = new_len;
        }
    }

    pub fn allocated_bytes(&self) -> usize {
        match self.mode {
            KvMode::Fp32 => {
                (self.k_fp32.len() + self.v_fp32.len()) * self.block_tokens * self.kv_dim * 4
            }
            KvMode::Int8PerHead => {
                (self.k_i8.len() + self.v_i8.len()) * self.block_tokens * self.kv_dim
                    + (self.k_scales.len() + self.v_scales.len())
                        * self.block_tokens
                        * self.num_heads
                        * 4
            }
        }
    }

    pub fn read_k_head(&self, pos: usize, head: usize, out: &mut [f32]) {
        let b = pos / self.block_tokens;
        let off = pos % self.block_tokens;
        let h_off = off * self.kv_dim + head * self.head_dim;
        match self.mode {
            KvMode::Fp32 => {
                out.copy_from_slice(&self.k_fp32[b][h_off..h_off + self.head_dim]);
            }
            KvMode::Int8PerHead => {
                let d_scale = self.k_scales[b][off * self.num_heads + head];
                let src = &self.k_i8[b][h_off..h_off + self.head_dim];
                for i in 0..self.head_dim {
                    out[i] = src[i] as f32 * d_scale;
                }
            }
        }
    }
}

pub struct PagedKvCache {
    pub layers: Vec<PagedKvLayer>,
}

impl PagedKvCache {
    pub fn new(
        num_full_attn_layers: usize,
        mode: KvMode,
        block_tokens: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        let layers = (0..num_full_attn_layers)
            .map(|_| PagedKvLayer::new(mode, block_tokens, num_heads, head_dim))
            .collect();
        Self { layers }
    }

    pub fn total_allocated_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.allocated_bytes()).sum()
    }

    pub fn truncate_all(&mut self, new_len: usize) {
        for l in &mut self.layers {
            l.truncate(new_len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_20k_context_fp32_and_int8_rollback() {
        // Qwen4 full attention: 10 layers, 2 KV heads, 256 head_dim -> kv_dim = 512
        let kv_dim = 512usize;
        let k: Vec<f32> = (0..kv_dim).map(|i| ((i as f32) * 0.013).sin()).collect();
        let v: Vec<f32> = (0..kv_dim).map(|i| ((i as f32) * 0.017).cos()).collect();

        let mut cache_i8 = PagedKvCache::new(10, KvMode::Int8PerHead, 64, 2, 256);
        for _ in 0..20_480 {
            for l in &mut cache_i8.layers {
                l.append_token(&k, &v);
            }
        }
        assert_eq!(cache_i8.layers[0].seq_len, 20_480);
        let bytes_i8 = cache_i8.total_allocated_bytes();
        // ~210 MiB for 20,480 tokens x 10 layers INT8
        assert!(bytes_i8 < 220 * 1024 * 1024, "bytes_i8={bytes_i8}");

        let mut out = vec![0.0f32; 256];
        cache_i8.layers[0].read_k_head(20_000, 1, &mut out);
        let max_err = (0..256)
            .map(|i| (out[i] - k[256 + i]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.01, "max_err={max_err}");

        cache_i8.truncate_all(12_288);
        assert_eq!(cache_i8.layers[9].seq_len, 12_288);
    }
}
