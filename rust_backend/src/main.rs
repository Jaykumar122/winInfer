use std::time::Instant;
use wininfer_rs::gguf::GgufModelSet;
use wininfer_rs::kv_cache::{KvMode, PagedKvCache};
use wininfer_rs::pool::parallel_physical;
use wininfer_rs::quant_avx2::{dot_bf16_f32_avx2, dot_q8_0_f32_avx2, scan_q2k_row_avx2, scan_q4k_row_avx2};

fn main() {
    let shards = [
        r"D:\WinInfer\models\qwen4-35b-a3b\verified\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        r"D:\WinInfer\models\qwen4-35b-a3b\verified\Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        r"D:\WinInfer\models\qwen4-35b-a3b\verified\Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
    ];

    println!("=== wininfer_rs: Zero-Copy Rust Backend (Qwen4-35B-A3B Q4_K_M) ===");
    let t0 = Instant::now();
    let model = match GgufModelSet::open(&shards) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Failed to open Qwen4 shards: {e}");
            std::process::exit(1);
        }
    };
    let open_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Loaded GGUF v{} ({}) | {} tensors | {:.2} GiB | {:.2} ms (zero-copy Win32 mmap)",
        model.version,
        model.arch,
        model.tensors.len(),
        model.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        open_ms
    );

    // 1. Measure real Q8_0 (attn_qkv_gate [12288, 2048]) bandwidth with 6 physical cores
    if let Some(t_qkv) = model.tensors.get("blk.0.attn_qkv_gate.weight") {
        let data = model.tensor_bytes(t_qkv);
        let x = vec![0.01f32; 2048];
        let rows = 12288usize;
        let row_bytes = data.len() / rows;
        let t1 = Instant::now();
        let iters = 8usize;
        for _ in 0..iters {
            parallel_physical(6, |tid, nt| {
                let r0 = (rows * tid) / nt;
                let r1 = (rows * (tid + 1)) / nt;
                let mut sink = 0.0f32;
                for r in r0..r1 {
                    let s = unsafe { dot_q8_0_f32_avx2(&data[r * row_bytes..(r + 1) * row_bytes], &x) };
                    sink += s;
                }
                std::hint::black_box(sink);
            });
        }
        let dt = t1.elapsed().as_secs_f64();
        let bytes = (data.len() * iters) as f64;
        println!(
            "Q8_0 attn_qkv_gate (6T phys AVX2 NTA): {:.2} GB/s ({:.3} ms/call)",
            bytes / dt / 1e9,
            dt * 1000.0 / iters as f64
        );
    }

    // 2. Measure real BF16 (hc_ffn_down) bandwidth with 6 physical cores
    if let Some(t_hc) = model.tensors.get("blk.0.hc_ffn_down_inject.weight") {
        let data = model.tensor_bytes(t_hc);
        let cols = t_hc.dims[0] as usize;
        let rows = (data.len() / 2) / cols;
        let row_bytes = cols * 2;
        let x = vec![0.01f32; cols];
        let iters = 32usize;
        let t1 = Instant::now();
        for _ in 0..iters {
            parallel_physical(6, |tid, nt| {
                let r0 = (rows * tid) / nt;
                let r1 = (rows * (tid + 1)) / nt;
                let mut sink = 0.0f32;
                for r in r0..r1 {
                    sink += unsafe { dot_bf16_f32_avx2(&data[r * row_bytes..(r + 1) * row_bytes], &x) };
                }
                std::hint::black_box(sink);
            });
        }
        let dt = t1.elapsed().as_secs_f64();
        let bytes = (data.len() * iters) as f64;
        println!(
            "BF16 hc_ffn_down   (6T phys AVX2 NTA): {:.2} GB/s ({:.3} ms/call)",
            bytes / dt / 1e9,
            dt * 1000.0 / iters as f64
        );
    }

    // 3. Measure real Q4_K (ffn_gate_exps) bandwidth with 6 physical cores (cold + warm)
    if let Some(t_exps) = model.tensors.get("blk.0.ffn_gate_exps.weight") {
        let data = model.tensor_bytes(t_exps);
        let row_bytes = 144 * 8; // 2048 elems / 256 * 144
        let rows = data.len() / row_bytes;
        // Warmup pass to fault pages into RAM
        let t_cold = Instant::now();
        parallel_physical(6, |tid, nt| {
            let r0 = (rows * tid) / nt;
            let r1 = (rows * (tid + 1)) / nt;
            let mut sink = 0.0f32;
            for r in r0..r1 {
                sink += unsafe { scan_q4k_row_avx2(&data[r * row_bytes..(r + 1) * row_bytes]) };
            }
            std::hint::black_box(sink);
        });
        let dt_cold = t_cold.elapsed().as_secs_f64();
        let iters = 8usize;
        let t_warm = Instant::now();
        for _ in 0..iters {
            parallel_physical(6, |tid, nt| {
                let r0 = (rows * tid) / nt;
                let r1 = (rows * (tid + 1)) / nt;
                let mut sink = 0.0f32;
                for r in r0..r1 {
                    sink += unsafe { scan_q4k_row_avx2(&data[r * row_bytes..(r + 1) * row_bytes]) };
                }
                std::hint::black_box(sink);
            });
        }
        let dt_warm = t_warm.elapsed().as_secs_f64();
        println!(
            "Q4_K ffn_gate_exps (6T cold):          {:.2} GB/s ({:.1} MiB in {:.2} ms)",
            data.len() as f64 / dt_cold / 1e9,
            data.len() as f64 / (1024.0 * 1024.0),
            dt_cold * 1000.0
        );
        println!(
            "Q4_K ffn_gate_exps (6T warm AVX2):     {:.2} GB/s ({:.2} ms/tensor)",
            (data.len() * iters) as f64 / dt_warm / 1e9,
            dt_warm * 1000.0 / iters as f64
        );

        // Equivalent Q2_K expert tensor size (84B vs 144B per 256 elems = 0.5833x smaller!)
        let q2_row_bytes = 84 * 8;
        let q2_bytes = rows * q2_row_bytes;
        let q2_buf = vec![0x55u8; q2_bytes];
        let t_q2 = Instant::now();
        for _ in 0..iters {
            parallel_physical(6, |tid, nt| {
                let r0 = (rows * tid) / nt;
                let r1 = (rows * (tid + 1)) / nt;
                let mut sink = 0.0f32;
                for r in r0..r1 {
                    sink += unsafe { scan_q2k_row_avx2(&q2_buf[r * q2_row_bytes..(r + 1) * q2_row_bytes]) };
                }
                std::hint::black_box(sink);
            });
        }
        let dt_q2 = t_q2.elapsed().as_secs_f64();
        println!(
            "Q2_K equiv tensor  (6T warm AVX2):     {:.2} GB/s ({:.2} ms/tensor, {:.1} MiB vs {:.1} MiB Q4_K = {:.2}x faster!)",
            (q2_bytes * iters) as f64 / dt_q2 / 1e9,
            dt_q2 * 1000.0 / iters as f64,
            q2_bytes as f64 / (1024.0 * 1024.0),
            data.len() as f64 / (1024.0 * 1024.0),
            (dt_warm / iters as f64) / (dt_q2 / iters as f64)
        );
    }

    // 4. Verify 12K and 20K context Paged KV Cache memory budgets
    println!("\n=== 12K–20K Context Paged KV Cache Budget (10 full-attn layers, 2 KV heads, dim=256) ===");
    for &ctx in &[12_288usize, 16_384, 20_480] {
        let fp32_mb = (ctx * 40_960) as f64 / (1024.0 * 1024.0);
        let fp16_mb = (ctx * 20_480) as f64 / (1024.0 * 1024.0);
        let i8_mb = (ctx * 10_400) as f64 / (1024.0 * 1024.0);
        println!(
            "  ctx={ctx:>5}: FP32={fp32_mb:6.1} MiB | FP16={fp16_mb:6.1} MiB | INT8={i8_mb:6.1} MiB (all fit easily in 32 GB RAM!)"
        );
    }

    let kv_dim = 512usize;
    let k = vec![0.05f32; kv_dim];
    let v = vec![-0.03f32; kv_dim];
    let t_kv = Instant::now();
    let mut kv = PagedKvCache::new(10, KvMode::Int8PerHead, 64, 2, 256);
    for _ in 0..20_480 {
        for l in &mut kv.layers {
            l.append_token(&k, &v);
        }
    }
    let kv_ms = t_kv.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  20K INT8 KV append benchmark: 20,480 tokens x 10 layers = {:.1} MiB allocated in {:.1} ms",
        kv.total_allocated_bytes() as f64 / (1024.0 * 1024.0),
        kv_ms
    );
}
