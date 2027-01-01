// WinInfer Qwen4-35B-A3B End-to-End Inference Engine Implementation
// Owner: Agent A (Architecture and Integration)

#include "wininfer/quant/quant_types.hpp"
#include "wininfer/runtime/qwen4_engine.hpp"

#include "wininfer/core/types.hpp"
#include "wininfer/cpu/ops_avx2.hpp"
#include "wininfer/cpu/ops_ref.hpp"
#include "wininfer/cpu/quant_types.hpp"
#include "wininfer/diagnostics/logger.hpp"
#include "wininfer/moe/moe_router.hpp"
#include "wininfer/quant/quant_decode.hpp"

#include <windows.h>
#include <psapi.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <sstream>
#include <thread>

namespace wininfer::runtime {

namespace {

inline void avx2_accumulate_gated_stream(
    const f32* x_c, const f32* g_c, f32* dst, u32 n, f32 inv_hc) noexcept {
    // sigmoid(v) = 1 / (1 + exp(-v)); accumulate dst[i] += inv_hc * x_c[i] * sigmoid(g_c[i])
    u32 i = 0;
    const __m256 v_inv = _mm256_set1_ps(inv_hc);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 v_min = _mm256_set1_ps(-88.0f);
    const __m256 v_max = _mm256_set1_ps(88.0f);
    const __m256 c1 = _mm256_set1_ps(1.0f);
    const __m256 c2 = _mm256_set1_ps(0.5f);
    const __m256 c3 = _mm256_set1_ps(0.16666667f);
    const __m256 c4 = _mm256_set1_ps(0.04166667f);
    const __m256 c5 = _mm256_set1_ps(0.00833333f);

    for (; i + 8 <= n; i += 8) {
        __m256 z = _mm256_sub_ps(v_zero, _mm256_loadu_ps(g_c + i));
        z = _mm256_max_ps(v_min, _mm256_min_ps(v_max, z));
        __m256 k = _mm256_round_ps(_mm256_mul_ps(z, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(k, v_ln2_hi, z);
        r = _mm256_fnmadd_ps(k, v_ln2_lo, r);
        __m256 p = _mm256_fmadd_ps(c5, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c1);
        p = _mm256_fmadd_ps(p, r, c1);
        __m256i ki = _mm256_cvtps_epi32(k);
        ki = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
        __m256 e = _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
        __m256 sg = _mm256_div_ps(v_one, _mm256_add_ps(v_one, e));
        __m256 xv = _mm256_mul_ps(v_inv, _mm256_loadu_ps(x_c + i));
        __m256 acc = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(xv, sg, acc));
    }
    for (; i < n; ++i) {
        const f32 sg = 1.0f / (1.0f + std::exp(-g_c[i]));
        dst[i] += inv_hc * (x_c[i] * sg);
    }
}

inline void avx2_fmadd_scaled(const f32* src, f32* dst, u32 n, f32 scale) noexcept {
    u32 i = 0;
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i + 0, _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + i + 0), _mm256_loadu_ps(dst + i + 0)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + i + 8), _mm256_loadu_ps(dst + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vs, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) {
        dst[i] += scale * src[i];
    }
}

u64 get_process_working_set_mb() {
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<u64>(pmc.WorkingSetSize) / (1024ULL * 1024ULL);
    }
    return 0;
}

f64 elapsed_ms(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<f64, std::milli>(t1 - t0).count();
}

}  // namespace

Qwen4Engine::~Qwen4Engine() {
    auto release_ref = [this](TensorViewRef& ref) {
        if (cuda_ && cuda_->is_available() && ref.vram.ptr != nullptr && !ref.vram_is_slice) {
            cuda_->free_vram(ref.vram);
        }
        ref.vram = cuda::VramAllocation{};
        ref.vram_is_slice = false;
    };
    release_ref(token_embd_ref_);
    release_ref(output_hc_down_ref_);
    release_ref(output_hc_up_ref_);
    release_ref(output_weight_ref_);
    for (auto& lr : layer_refs_) {
        release_ref(lr.hc_attn_down);
        release_ref(lr.hc_attn_up);
        release_ref(lr.hc_ffn_down);
        release_ref(lr.hc_ffn_up);
        release_ref(lr.attn_q);
        release_ref(lr.attn_k);
        release_ref(lr.attn_v);
        release_ref(lr.indexer_q);
        release_ref(lr.indexer_k);
        release_ref(lr.attn_output);
        release_ref(lr.attn_qkv_gate);
        release_ref(lr.ssm_beta_alpha);
        release_ref(lr.ssm_out);
        release_ref(lr.ple_key);
        release_ref(lr.ple_value);
    }
    release_ref(mtp_refs_.eh_proj);
    release_ref(mtp_refs_.hc_head_down);
    release_ref(mtp_refs_.hc_head_up);
    release_ref(mtp_refs_.output_weight);
    release_ref(mtp_refs_.layer.hc_attn_down);
    release_ref(mtp_refs_.layer.hc_attn_up);
    release_ref(mtp_refs_.layer.hc_ffn_down);
    release_ref(mtp_refs_.layer.hc_ffn_up);
    release_ref(mtp_refs_.layer.attn_q);
    release_ref(mtp_refs_.layer.attn_output);
    release_ref(mtp_refs_.layer.attn_k);
    release_ref(mtp_refs_.layer.attn_v);
    if (cuda_ && cuda_->is_available()) {
        if (mtp_eh_arena_.ptr != nullptr) {
            cuda_->free_vram(mtp_eh_arena_);
        }
        if (resident_arena_.ptr != nullptr) {
            cuda_->free_vram(resident_arena_);
        }
    }
    mtp_eh_we_vram_ = cuda::VramAllocation{};
    mtp_eh_wh_vram_ = cuda::VramAllocation{};
    if (ple_pager_) {
        ple_pager_->close();
    }
    if (ple_async_io_) {
        ple_async_io_->shutdown();
    }
    kv_hierarchy_.shutdown();
    if (cuda_) {
        cuda_->shutdown();
    }
}

Status Qwen4Engine::load(const std::vector<std::filesystem::path>& shard_paths,
                         const EngineConfig& cfg) {
    const auto t_start = std::chrono::steady_clock::now();
    auto t_stage = std::chrono::steady_clock::now();
    auto log_stage = [&](const char* name) {
        const auto now = std::chrono::steady_clock::now();
        diag::Logger::instance().log(diag::LogLevel::Info, "Runtime",
            std::string("load stage ") + name + ": " + std::to_string(elapsed_ms(t_stage)) + " ms");
        t_stage = now;
    };
    cfg_ = cfg;

    auto ms_res = GgufModelSet::open(shard_paths);
    if (!ms_res.is_ok()) {
        return ms_res.status();
    }
    model_set_ = std::move(ms_res.value());

    // Parse Qwen4 config & BPE tokenizer from GGUF metadata
    auto cfg_res = qwen4::Qwen4Config::from_gguf_model_set(model_set_);
    if (!cfg_res.is_ok()) {
        return cfg_res.status();
    }
    qwen_cfg_ = std::move(cfg_res.value());
    auto tok_res = tokenizer::BpeTokenizer::from_gguf_model_set(model_set_);
    if (!tok_res.is_ok()) {
        return tok_res.status();
    }
    tokenizer_ = std::move(tok_res.value());
    log_stage("open+metadata+tokenizer");

    // Fail fast (before mapping 15+ GB) if any compute tensor uses a quantization format the
    // WinInfer kernels cannot execute, and name the formats so the UI can explain it.
    {
        std::vector<std::string> bad;
        for (const auto& ti : model_set_.tensors()) {
            const QuantTypeTraits tr = get_quant_traits(ti.type);
            const bool exec_ok = tr.decode_supported ||
                                 cpu::ggml_row_bytes(static_cast<u32>(ti.type), 256) != 0;
            if (!exec_ok) {
                const std::string n(ggml_type_name(ti.type));
                if (std::find(bad.begin(), bad.end(), n) == bad.end()) bad.push_back(n);
            }
        }
        if (!bad.empty()) {
            std::string list;
            for (const auto& b : bad) {
                if (!list.empty()) list += ", ";
                list += b;
            }
            return Status::error(StatusCode::UnsupportedFormat,
                "Unsupported quantization format(s) in this GGUF: " + list +
                ". WinInfer runs F32/F16/BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K..Q6_K, IQ4_NL and IQ4_XS. "
                "Use a K-quant build (e.g. Q3_K_XL or Q4_K_S) of this model.");
        }
    }

    // Map shards lazily in 64-bit virtual address space (budget=0 => OS demand-paging)
    auto map_res = MappedModelLoader::open(model_set_, 0);
    if (!map_res.is_ok()) {
        return map_res.status();
    }
    mmap_loader_ = std::move(map_res.value());

    Status val_st = resolve_and_validate_tensors();
    if (!val_st.is_ok()) {
        return val_st;
    }
    log_stage("resolve_tensors");

    // Open PlePager on the backing shard for per_layer_token_embd.weight (10.73 GiB IQ4_NL)
    if (const GgufTensorInfo* ple_info = model_set_.find_tensor("per_layer_token_embd.weight")) {
        // n-gram table type: IQ4_NL (Unsloth/official), Q8_0 or BF16 (ISTA-DASLab builds), ...
        ple_type_id_ = static_cast<u32>(ple_info->type);
        if (cpu::ggml_row_bytes(ple_type_id_, qwen_cfg_.ple_embed_dim) == 0 ||
            !get_quant_traits(ple_info->type).decode_supported) {
            return Status::error(StatusCode::UnsupportedFormat,
                std::string("Unsupported n-gram (PLE) table type: ") + std::string(ggml_type_name(ple_info->type)));
        }
        if (cfg_.enable_async_ple) {
            ple_async_io_ = std::make_unique<storage::AsyncIoEngine>();
            storage::AsyncIoConfig acfg;
            acfg.max_queue_depth = 64;
            acfg.worker_threads = 2;
            Status ast = ple_async_io_->initialize(acfg);
            if (!ast.is_ok()) {
                ple_async_io_.reset();
            }
        }
        ple_pager_ = std::make_unique<ple::PlePager>();
        ple::PlePagerConfig pcfg;
        pcfg.file_path = model_set_.shards()[ple_info->shard_index].path();
        pcfg.table_offset = ple_info->absolute_offset;
        pcfg.table_size = ple_info->byte_size;
        pcfg.page_size = (cfg_.ple_page_size > 0) ? cfg_.ple_page_size : 16384;
        pcfg.ram_budget_bytes = cfg_.ple_cache_bytes;
        Status pst = ple_pager_->open(pcfg, ple_async_io_.get());
        if (!pst.is_ok()) {
            return pst;
        }
    }
    log_stage("ple_pager");

    // Initialize CPU ThreadPool (decode stays on physical cores; Auto prefill uses SMT threads
    // because large-M MoE/attention prefill is compute-bound: +15-20% prefill on 6C/12T Zen 2).
    pool_ = std::make_unique<cpu::ThreadPool>(cfg_.num_threads, cfg_.pin_physical_cores);
    u32 eff_prefill_threads = cfg_.prefill_threads;
    if (eff_prefill_threads == 0u && cfg_.prefill_mode == PrefillMode::Auto) {
        static const bool disable_auto_smt = []() {
            const char* v = std::getenv("WININFER_DISABLE_AUTO_PF_SMT");
            return v != nullptr && v[0] == '1';
        }();
        if (!disable_auto_smt) {
            const u32 hw = (std::min<u32>)(16u, static_cast<u32>(std::thread::hardware_concurrency()));
            if (hw > cfg_.num_threads) {
                eff_prefill_threads = hw;
            }
        }
    }
    if (eff_prefill_threads > 0u && eff_prefill_threads != cfg_.num_threads) {
        // Short idle spin (~8K pauses ≈ 60 us on Zen 2) prevents SMT siblings from burning
        // Core 0 execution units and TDP during GPU HC/DeltaNet waits in prefill.
        prefill_pool_ = std::make_unique<cpu::ThreadPool>(eff_prefill_threads, cfg_.pin_physical_cores, 8192u);
    } else {
        prefill_pool_.reset();
    }

    // Initialize optional HyperCache
    if (cfg_.enable_hypercache) {
        hypercache_ = std::make_unique<hypercache::HyperCacheManager>();
        hypercache::HyperCacheConfig hcfg;
        hcfg.ram_budget_bytes = cfg_.hypercache_ram_bytes;
        hcfg.ssd_dir = cfg_.hypercache_dir;
        Status hst = hypercache_->initialize(hcfg);
        if (!hst.is_ok()) {
            return hst;
        }
    }

    // Initialize optional CUDA backend & Adaptive Hybrid Scheduler
    cuda_ = std::make_unique<cuda::CudaBackend>();
    if (cfg_.enable_cuda) {
        const char* gv2_env = std::getenv("WININFER_GPU_DENSE_V2_C056");
        const bool gv2 = (gv2_env && gv2_env[0] == '1');
        const u64 default_cap = gv2 ? (3000ULL * 1024ULL * 1024ULL)
                                    : (3072ULL * 1024ULL * 1024ULL);
        const u64 cap = (cfg_.gpu_vram_budget_mb > 0)
            ? (cfg_.gpu_vram_budget_mb * 1024ULL * 1024ULL)
            : default_cap;
        Status cst = cuda_->initialize(0, cap);
        if (!cst.is_ok()) {
            diag::Logger::instance().log(diag::LogLevel::Warn, "Runtime",
                "CUDA init skipped/unavailable: " + cst.to_string());
        }
    }
    scheduler_ = std::make_unique<scheduler::HybridScheduler>();
    scheduler_->set_cuda_backend(cuda_.get());
    log_stage("pools+hypercache+cuda_init");
    if (cuda_ && cuda_->is_available()) {
        upload_selected_gpu_tensors();
#ifdef WININFER_ENABLE_CUDA
        if (const char* dn_env = std::getenv("WININFER_GPU_DELTANET_C064");
            dn_env != nullptr && dn_env[0] == '1') {
            auto gdn = std::make_unique<cuda::GpuDeltaNet>();
            u32 dn_count = 0u;
            for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
                if (!qwen_cfg_.is_full_attention_layer(l)) ++dn_count;
            }
            if (gdn->init(dn_count,
                          qwen_cfg_.hidden_size,
                          qwen_cfg_.linear_num_key_heads,
                          qwen_cfg_.linear_num_value_heads,
                          qwen_cfg_.linear_key_head_dim,
                          qwen_cfg_.linear_value_head_dim,
                          qwen_cfg_.linear_conv_kernel_dim,
                          qwen_cfg_.rms_norm_eps)) {
                // GpuDeltaNet kernels consume Q8_0. Other formats (Q4_K/Q5_K/Q6_K/IQ4_XS from
                // mixed-precision GGUFs) are transcoded to Q8_0 once at load time.
                std::vector<std::vector<u8>> dn_transcoded;
                auto as_q8_0 = [&](const TensorViewRef& ref, u64 rows, u64 cols,
                                   const u8*& out_ptr, u64& out_bytes) -> bool {
                    if (ref.type_id == 8u) {
                        out_ptr = ref.data;
                        out_bytes = ref.byte_size;
                        return true;
                    }
                    if (cols % 32u != 0 || !get_quant_traits(static_cast<GGMLType>(ref.type_id)).decode_supported) {
                        return false;
                    }
                    const u64 src_row = cpu::ggml_row_bytes(ref.type_id, cols);
                    if (src_row == 0 || src_row * rows > ref.byte_size) return false;
                    std::vector<u8> q8(static_cast<size_t>(rows * (cols / 32u) * 34u));
                    std::vector<f32> rowf(static_cast<size_t>(cols));
                    for (u64 r = 0; r < rows; ++r) {
                        if (!dequantize_row_to_f32(static_cast<GGMLType>(ref.type_id), ref.data + r * src_row,
                                                   rowf.data(), cols).is_ok()) {
                            return false;
                        }
                        u8* dst = q8.data() + r * (cols / 32u) * 34u;
                        for (u64 b = 0; b < cols / 32u; ++b) {
                            const f32* x = rowf.data() + b * 32u;
                            f32 amax = 0.0f;
                            for (u32 i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(x[i]));
                            const f32 d = amax / 127.0f;
                            const f32 id = d > 0.0f ? 1.0f / d : 0.0f;
                            const u16 dh = f32_to_f16(d);
                            std::memcpy(dst, &dh, 2);
                            for (u32 i = 0; i < 32; ++i) {
                                const i32 q = static_cast<i32>(std::lround(x[i] * id));
                                dst[2 + i] = static_cast<u8>(static_cast<i8>((std::clamp)(q, -127, 127)));
                            }
                            dst += 34;
                        }
                    }
                    out_bytes = q8.size();
                    dn_transcoded.push_back(std::move(q8));
                    out_ptr = dn_transcoded.back().data();
                    return true;
                };
                bool ok = true;
                {
                    auto align256 = [](u64 n) -> u64 { return (n + 255ULL) & ~255ULL; };
                    u64 total_w_bytes = 0u;
                    const u32 dn_key = qwen_cfg_.linear_num_key_heads * qwen_cfg_.linear_key_head_dim;
                    const u32 dn_val = qwen_cfg_.linear_num_value_heads * qwen_cfg_.linear_value_head_dim;
                    const u32 dn_conv = 2u * dn_key + dn_val;
                    const u64 qkvg_q8_bytes = (2ull * dn_key + 2ull * dn_val) * (qwen_cfg_.hidden_size / 32ull) * 34ull;
                    const u64 sso_q8_bytes = static_cast<u64>(qwen_cfg_.hidden_size) * (dn_val / 32ull) * 34ull;
                    const u64 cw_bytes = static_cast<u64>(dn_conv) * 4ull * sizeof(f32);
                    const u64 hv_bytes = static_cast<u64>(qwen_cfg_.linear_num_value_heads) * sizeof(f32);
                    const u64 nw_bytes = static_cast<u64>(qwen_cfg_.linear_value_head_dim) * sizeof(f32);
                    const u64 hc_norm_bytes = static_cast<u64>(qwen_cfg_.hc_count) * qwen_cfg_.hidden_size * sizeof(f32);
                    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
                        if (qwen_cfg_.is_full_attention_layer(l)) continue;
                        const auto& lr = layer_refs_[l];
                        total_w_bytes += align256(lr.attn_qkv_gate.type_id == 8u ? lr.attn_qkv_gate.byte_size : qkvg_q8_bytes);
                        total_w_bytes += align256(lr.ssm_out.type_id == 8u ? lr.ssm_out.byte_size : sso_q8_bytes);
                        total_w_bytes += align256(cw_bytes) + 2ull * align256(hv_bytes) + align256(nw_bytes);
                        if (lr.ssm_beta_alpha.type_id == 30u && lr.ssm_beta_alpha.byte_size > 0u) {
                            total_w_bytes += align256(lr.ssm_beta_alpha.byte_size);
                        }
                        if (lr.hc_attn_norm != nullptr && lr.hc_attn_down.vram.ptr != nullptr && lr.hc_attn_up.vram.ptr != nullptr) {
                            total_w_bytes += align256(hc_norm_bytes);
                        }
                    }
                    (void)gdn->init_weight_arena(total_w_bytes);
                }
                u32 dn_i = 0u;
                for (u32 l = 0; l < qwen_cfg_.num_hidden_layers && ok; ++l) {
                    if (qwen_cfg_.is_full_attention_layer(l)) continue;
                    const auto& lr = layer_refs_[l];
                    const u32 dn_key = qwen_cfg_.linear_num_key_heads * qwen_cfg_.linear_key_head_dim;
                    const u32 dn_val = qwen_cfg_.linear_num_value_heads * qwen_cfg_.linear_value_head_dim;
                    const u8* qkvg_ptr = nullptr;
                    u64 qkvg_bytes = 0;
                    const u8* sso_ptr = nullptr;
                    u64 sso_bytes = 0;
                    if (!as_q8_0(lr.attn_qkv_gate, 2ull * dn_key + 2ull * dn_val, qwen_cfg_.hidden_size, qkvg_ptr, qkvg_bytes) ||
                        !as_q8_0(lr.ssm_out, qwen_cfg_.hidden_size, dn_val, sso_ptr, sso_bytes)) {
                        ok = false;
                        break;
                    }
                    const u32 dn_cur = dn_i++;
                    ok = gdn->upload_layer(
                        dn_cur,
                        qkvg_ptr,
                        qkvg_bytes,
                        sso_ptr,
                        sso_bytes,
                        lr.ssm_conv1d,
                        lr.ssm_a,
                        lr.ssm_dt_bias,
                        lr.ssm_norm,
                        (lr.ssm_beta_alpha.type_id == 30u) ? lr.ssm_beta_alpha.data : nullptr,
                        (lr.ssm_beta_alpha.type_id == 30u) ? lr.ssm_beta_alpha.byte_size : 0u);
                    if (ok && lr.hc_attn_norm != nullptr &&
                        lr.hc_attn_down.vram.ptr != nullptr && lr.hc_attn_up.vram.ptr != nullptr) {
                        if (gdn->bind_hc_attn(
                                dn_cur,
                                lr.hc_attn_norm,
                                lr.hc_attn_down.vram.ptr, lr.hc_attn_down.gpu_type_id(),
                                lr.hc_attn_up.vram.ptr, lr.hc_attn_up.gpu_type_id(),
                                qwen_cfg_.hc_count, qwen_cfg_.hc_lowrank) &&
                            lr.hc_ffn_norm_vram.valid() &&
                            lr.hc_ffn_down.vram.ptr != nullptr && lr.hc_ffn_up.vram.ptr != nullptr) {
                            (void)gdn->bind_hc_ffn(
                                dn_cur,
                                static_cast<const f32*>(lr.hc_ffn_norm_vram.ptr),
                                lr.hc_ffn_down.vram.ptr, lr.hc_ffn_down.gpu_type_id(),
                                lr.hc_ffn_up.vram.ptr, lr.hc_ffn_up.gpu_type_id());
                        }
                    }
                }
                if (ok && gdn->finish_uploads()) {
                    gdn->mark_ready();
                    diag::Logger::instance().log(diag::LogLevel::Info, "CUDA",
                        "GpuDeltaNet C064 ready: " + std::to_string(dn_count) + " layers (" +
                        std::to_string(gdn->allocated_bytes() / (1024ULL * 1024ULL)) + " MiB), free_vram=" +
                        std::to_string(cuda_->query_free_vram_bytes() / (1024ULL * 1024ULL)) + " MiB");
                    gpu_dn_ = std::move(gdn);
                } else {
                    diag::Logger::instance().log(diag::LogLevel::Warn, "CUDA",
                        "GpuDeltaNet C064 upload failed; falling back to CPU DeltaNet");
                }
            } else {
                diag::Logger::instance().log(diag::LogLevel::Warn, "CUDA",
                    "GpuDeltaNet C064 init failed; falling back to CPU DeltaNet");
            }
        }
#endif
    }
    log_stage("gpu_upload");

    // Allocate layer states
    kv_hierarchy_.shutdown();
    deltanet_states_.resize(qwen_cfg_.num_hidden_layers);
    kv_states_.resize(qwen_cfg_.num_hidden_layers);
    layer_to_dn_idx_.assign(qwen_cfg_.num_hidden_layers, UINT32_MAX);
    num_dn_layers_ = 0;

    u32 num_kv_layers = 0;
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        if (qwen_cfg_.is_full_attention_layer(l)) {
            ++num_kv_layers;
        }
    }

    const bool use_kv_hierarchy =
        (cfg_.kv_config.mode != kv::KvCacheMode::RamOnly ||
         cfg_.kv_config.compression != kv::KvCompression::NoneF32 ||
         cfg_.kv_config.stats_enabled) &&
        num_kv_layers > 0;

    if (use_kv_hierarchy) {
        auto fnv1a_bytes = [](u64 h, const void* data, size_t len) -> u64 {
            const auto* p = static_cast<const u8*>(data);
            for (size_t i = 0; i < len; ++i) {
                h ^= static_cast<u64>(p[i]);
                h *= 1099511628211ULL;
            }
            return h;
        };
        constexpr u64 kFnvOffset = 14695981039346656037ULL;
        std::string arch = "qwen4";
        if (!model_set_.shards().empty()) {
            const auto& meta = model_set_.shards()[0].metadata();
            if (auto it = meta.find("general.architecture"); it != meta.end()) {
                if (const auto* s = it->second.as_string()) {
                    arch = *s;
                }
            }
        }
        u64 model_rev_hash = kFnvOffset;
        model_rev_hash = fnv1a_bytes(model_rev_hash, arch.data(), arch.size());
        model_rev_hash = fnv1a_bytes(model_rev_hash, &qwen_cfg_.num_hidden_layers, sizeof(qwen_cfg_.num_hidden_layers));
        model_rev_hash = fnv1a_bytes(model_rev_hash, &qwen_cfg_.hidden_size, sizeof(qwen_cfg_.hidden_size));
        model_rev_hash = fnv1a_bytes(model_rev_hash, &qwen_cfg_.vocab_size, sizeof(qwen_cfg_.vocab_size));

        u64 kv_layout_hash = kFnvOffset;
        kv_layout_hash = fnv1a_bytes(kv_layout_hash, &num_kv_layers, sizeof(num_kv_layers));
        kv_layout_hash = fnv1a_bytes(kv_layout_hash, &qwen_cfg_.num_key_value_heads, sizeof(qwen_cfg_.num_key_value_heads));
        kv_layout_hash = fnv1a_bytes(kv_layout_hash, &qwen_cfg_.head_dim, sizeof(qwen_cfg_.head_dim));
        kv_layout_hash = fnv1a_bytes(kv_layout_hash, &cfg_.kv_config.block_size_tokens, sizeof(cfg_.kv_config.block_size_tokens));
        const u8 comp_u8 = static_cast<u8>(cfg_.kv_config.compression);
        kv_layout_hash = fnv1a_bytes(kv_layout_hash, &comp_u8, sizeof(comp_u8));

        Status kh_st = kv_hierarchy_.init(
            cfg_.kv_config,
            num_kv_layers,
            qwen_cfg_.num_key_value_heads,
            qwen_cfg_.head_dim,
            model_rev_hash,
            kv_layout_hash,
            0);
        if (!kh_st.is_ok()) return kh_st;
    }

    u32 kv_idx = 0;
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        if (qwen_cfg_.is_full_attention_layer(l)) {
            Status st = kv_states_[l].init(
                cfg_.max_seq_len,
                qwen_cfg_.num_key_value_heads,
                qwen_cfg_.head_dim,
                qwen_cfg_.indexer_kv_heads,
                qwen_cfg_.indexer_head_dim,
                use_kv_hierarchy ? &kv_hierarchy_ : nullptr,
                kv_idx++);
            if (!st.is_ok()) return st;
        } else {
            layer_to_dn_idx_[l] = num_dn_layers_++;
            Status st = deltanet_states_[l].init(
                qwen_cfg_.linear_num_key_heads,
                qwen_cfg_.linear_num_value_heads,
                qwen_cfg_.linear_key_head_dim,
                qwen_cfg_.linear_value_head_dim,
                qwen_cfg_.linear_conv_kernel_dim);
            if (!st.is_ok()) return st;
        }
    }
    log_stage("state_alloc");

    // Allocate reusable scratch buffers
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc_dim = qwen_cfg_.hc_count * hs;
    streams_.assign(hc_dim, 0.0f);
    streams_next_.assign(hc_dim, 0.0f);
    layer_in_.assign(hs, 0.0f);
    attn_out_.assign(hs, 0.0f);
    moe_out_.assign(hs, 0.0f);
    router_logits_.assign(qwen_cfg_.num_experts, 0.0f);
    const u32 ple_hist = (qwen_cfg_.ple_conv_kernel_size > 0 && qwen_cfg_.ngram_size > 0)
        ? (qwen_cfg_.ple_conv_kernel_size - 1) * qwen_cfg_.ngram_size + 1
        : 1;
    ple_conv_buf_.assign(static_cast<size_t>(ple_hist) * hc_dim, 0.0f);
    ple_conv_pos_ = 0;
    logits_.assign(qwen_cfg_.vocab_size, 0.0f);

    // Preallocate forward-pass scratch buffers
    tok_emb_buf_.assign(hs, 0.0f);
    inject_w_buf_.assign(qwen_cfg_.hc_count, 0.0f);
    hc_xn_buf_.assign(hc_dim, 0.0f);
    hc_down_buf_.assign(qwen_cfg_.hc_lowrank + qwen_cfg_.hc_count, 0.0f);
    hc_gate_buf_.assign(hc_dim, 0.0f);

    const u32 n_gram = qwen_cfg_.ngram_size;
    const u32 per_gram = qwen_cfg_.heads_per_ngram;
    const u32 n_heads_ple = (n_gram > 1) ? (n_gram - 1) * per_gram : 0;
    const u32 ple_hdim = qwen_cfg_.ple_embed_dim;
    const u64 ple_row_bytes = cpu::ggml_row_bytes(ple_type_id_, ple_hdim);
    ple_ctx_buf_.assign((std::max<u32>)(1u, n_gram), 0u);
    ple_offsets_buf_.assign(n_heads_ple, 0u);
    ple_raw_rows_buf_.assign(static_cast<size_t>(n_heads_ple) * ple_row_bytes, 0u);
    ple_emb_buf_.assign(static_cast<size_t>(n_heads_ple) * ple_hdim, 0.0f);
    ple_key_buf_.assign(hc_dim, 0.0f);
    ple_value_buf_.assign(hs, 0.0f);
    ple_key_norm_buf_.assign(hc_dim, 0.0f);
    ple_qry_norm_buf_.assign(hc_dim, 0.0f);
    ple_gated_buf_.assign(hc_dim, 0.0f);
    ple_norm_conv_buf_.assign(hc_dim, 0.0f);
    ple_conv_out_buf_.assign(hc_dim, 0.0f);

    const u32 q_dim = qwen_cfg_.num_attention_heads * qwen_cfg_.head_dim;
    const u32 kv_dim = qwen_cfg_.num_key_value_heads * qwen_cfg_.head_dim;
    q_and_gate_buf_.assign(q_dim * 2, 0.0f);
    q_buf_.assign(q_dim, 0.0f);
    gate_buf_.assign(q_dim, 0.0f);
    k_buf_.assign(kv_dim, 0.0f);
    v_buf_.assign(kv_dim, 0.0f);
    idx_q_buf_.assign(static_cast<size_t>(qwen_cfg_.indexer_n_heads) * qwen_cfg_.indexer_head_dim, 0.0f);
    idx_k_buf_.assign(static_cast<size_t>(qwen_cfg_.indexer_kv_heads) * qwen_cfg_.indexer_head_dim, 0.0f);
    attn_val_buf_.assign(q_dim, 0.0f);

    const u32 dn_key_dim = qwen_cfg_.linear_num_key_heads * qwen_cfg_.linear_key_head_dim;
    const u32 dn_val_dim = qwen_cfg_.linear_num_value_heads * qwen_cfg_.linear_value_head_dim;
    const u32 dn_conv_dim = 2u * dn_key_dim + dn_val_dim;
    qkv_gate_buf_.assign(dn_conv_dim + dn_val_dim, 0.0f);
    beta_alpha_buf_.assign(qwen_cfg_.linear_num_value_heads * 2, 0.0f);
    ssm_val_buf_.assign(dn_val_dim, 0.0f);

    moe_ws_.ensure(
        qwen_cfg_.num_experts,
        qwen_cfg_.num_experts_per_tok,
        hs,
        qwen_cfg_.moe_intermediate_size,
        qwen_cfg_.shared_expert_intermediate_size);
    moe_ws_.backend = cfg_.moe_backend;
    moe_ws_.init((std::max<u32>)(
        pool_->num_threads(),
        prefill_pool_ ? prefill_pool_->num_threads() : 0u));

    if (cfg_.enable_expert_cache) {
        moe::ExpertCacheConfig ecc;
        ecc.enabled = true;
        ecc.copy_weights = cfg_.expert_cache_copy;
        ecc.policy = cfg_.expert_cache_policy;
        ecc.capacity_bytes = cfg_.expert_cache_mb * 1024ULL * 1024ULL;
        ecc.num_layers = qwen_cfg_.num_hidden_layers;
        ecc.num_experts = qwen_cfg_.num_experts;
        expert_cache_.init(ecc);
        moe_ws_.expert_cache = &expert_cache_;
    } else {
        moe_ws_.expert_cache = nullptr;
    }
    moe_ws_.cuda_backend = (cuda_ && cuda_->is_available()) ? cuda_.get() : nullptr;
#ifdef WININFER_ENABLE_CUDA
    if (cuda_ && cuda_->is_available()) {
        gpu_moe_offload_ = std::make_unique<cuda::GpuMoeOffload>();
        moe_ws_.gpu_moe_offload = gpu_moe_offload_.get();
    } else {
        gpu_moe_offload_.reset();
        moe_ws_.gpu_moe_offload = nullptr;
    }
#else
    moe_ws_.gpu_moe_offload = nullptr;
#endif

    if (cfg_.enable_expert_predictor || cfg_.enable_routing_stats) {
        moe::PredictorConfig pc;
        pc.enabled = cfg_.enable_expert_predictor;
        pc.track_stats = cfg_.enable_routing_stats;
        pc.speculative_prefetch = cfg_.enable_speculative_prefetch;
        pc.num_layers = qwen_cfg_.num_hidden_layers;
        pc.num_experts = qwen_cfg_.num_experts;
        pc.top_k = qwen_cfg_.num_experts_per_tok;
        pc.prefetch_budget = cfg_.predictor_budget;
        pc.confidence_threshold = cfg_.predictor_confidence;
        expert_predictor_.init(pc);
        moe_ws_.predictor = &expert_predictor_;
    } else {
        moe_ws_.predictor = nullptr;
    }
    log_stage("scratch+moe+expert");

    if (!cfg_.mtp_model_path.empty()) {
        Status mst = load_mtp(cfg_.mtp_model_path);
        if (!mst.is_ok()) {
            return mst;
        }
        log_stage("mtp_load");
    }

    if (!cfg_.dflash2_model_path.empty()) {
        Status dst = dflash2_engine_.load(cfg_.dflash2_model_path, cfg_.dflash2_threads);
        if (!dst.is_ok()) {
            return Status::error(dst.code(), "DFlash2 load failed: " + dst.message());
        }
        const auto& dcfg = dflash2_engine_.config();
        const u32 max_cap = (std::max<u32>)(dcfg.block_size, (std::max<u32>)(8u, cfg_.prefill_batch_size));
        dflash2_capture_.configure(
            {dcfg.target_layers[0], dcfg.target_layers[1], dcfg.target_layers[2],
             dcfg.target_layers[3], dcfg.target_layers[4]},
            qwen_cfg_.hidden_size,
            max_cap);
        dflash2_hidden_ws_.assign(static_cast<size_t>(dcfg.block_size) * dcfg.hidden_size, 0.0f);
        dflash2_gate_ws_.assign(static_cast<size_t>(dcfg.block_size) * dcfg.selector_rank, 0.0f);
        if (cfg_.dflash2_speculative) {
            dflash2_embeds_ws_.assign(static_cast<size_t>(dcfg.block_size) * dcfg.hidden_size, 0.0f);
            dflash2_draft_logits_.assign(static_cast<size_t>(dcfg.block_size) * qwen_cfg_.vocab_size, 0.0f);
            dflash2_verify_logits_.assign(static_cast<size_t>(dcfg.block_size) * qwen_cfg_.vocab_size, 0.0f);
            allocate_mtp_checkpoints(dcfg.block_size);
        }
        dflash2_loaded_ = true;
        log_stage("dflash_load");
    }

    diag::Logger::instance().log(diag::LogLevel::Info, "Runtime",
        "Qwen4Engine loaded in " + std::to_string(elapsed_ms(t_start)) + " ms, WorkingSet=" +
        std::to_string(get_process_working_set_mb()) + " MB");
    return Status::ok();
}

Status Qwen4Engine::resolve_and_validate_tensors() {
    auto resolve_ref = [this](const std::string& name, TensorViewRef& out) -> Status {
        const GgufTensorInfo* info = model_set_.find_tensor(name);
        if (!info) {
            return Status::error(StatusCode::IntegrityError, "Missing required tensor: " + name);
        }
        auto view_res = mmap_loader_.get_tensor_view(*info);
        if (!view_res.is_ok()) {
            return view_res.status();
        }
        out.info = info;
        out.data = view_res.value().data;
        out.byte_size = info->byte_size;
        out.type_id = static_cast<u32>(info->type);
        return Status::ok();
    };
    auto resolve_f32 = [&](const std::string& name, const f32*& out_ptr) -> Status {
        TensorViewRef tv;
        Status st = resolve_ref(name, tv);
        if (!st.is_ok()) return st;
        out_ptr = reinterpret_cast<const f32*>(tv.data);
        return Status::ok();
    };

    Status st = resolve_ref("token_embd.weight", token_embd_ref_);
    if (!st.is_ok()) return st;
    token_embd_row_bytes_ = cpu::ggml_row_bytes(token_embd_ref_.type_id, qwen_cfg_.hidden_size);
    st = resolve_f32("output_hc_norm.weight", output_hc_norm_ptr_);
    if (!st.is_ok()) return st;
    st = resolve_ref("output_hc_down.weight", output_hc_down_ref_);
    if (!st.is_ok()) return st;
    st = resolve_ref("output_hc_up.weight", output_hc_up_ref_);
    if (!st.is_ok()) return st;
    st = resolve_ref("output.weight", output_weight_ref_);
    if (!st.is_ok()) return st;

    layer_refs_.assign(qwen_cfg_.num_hidden_layers, LayerTensorRefs{});
    ple_conv1d_f32_.clear();

    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        LayerTensorRefs& lr = layer_refs_[l];

        if (!(st = resolve_f32(p + "hc_attn_norm.weight", lr.hc_attn_norm)).is_ok()) return st;
        if (!(st = resolve_ref(p + "hc_attn_down_inject.weight", lr.hc_attn_down)).is_ok()) return st;
        if (!(st = resolve_ref(p + "hc_attn_up.weight", lr.hc_attn_up)).is_ok()) return st;
        if (!(st = resolve_f32(p + "hc_ffn_norm.weight", lr.hc_ffn_norm)).is_ok()) return st;
        if (!(st = resolve_ref(p + "hc_ffn_down_inject.weight", lr.hc_ffn_down)).is_ok()) return st;
        if (!(st = resolve_ref(p + "hc_ffn_up.weight", lr.hc_ffn_up)).is_ok()) return st;

        TensorViewRef router_tv, gate_tv, up_tv, down_tv, sg_tv, su_tv, sd_tv, sog_tv;
        if (!(st = resolve_ref(p + "ffn_gate_inp.weight", router_tv)).is_ok()) return st;
        if (!(st = resolve_ref(p + "ffn_gate_exps.weight", gate_tv)).is_ok()) return st;
        if (!(st = resolve_ref(p + "ffn_up_exps.weight", up_tv)).is_ok()) return st;
        if (!(st = resolve_ref(p + "ffn_down_exps.weight", down_tv)).is_ok()) return st;
        if (!(st = resolve_ref(p + "ffn_gate_shexp.weight", sg_tv)).is_ok()) return st;
        if (!(st = resolve_ref(p + "ffn_up_shexp.weight", su_tv)).is_ok()) return st;
        if (!(st = resolve_ref(p + "ffn_down_shexp.weight", sd_tv)).is_ok()) return st;
        if (!(st = resolve_ref(p + "ffn_gate_inp_shexp.weight", sog_tv)).is_ok()) return st;

        lr.moe.num_experts = qwen_cfg_.num_experts;
        u32 eff_top_k = qwen_cfg_.num_experts_per_tok;
    if (const char* tk_env = std::getenv("WININFER_MOE_TOPK_C058")) {
        const int tk = std::atoi(tk_env);
        if (tk >= 1 && static_cast<u32>(tk) <= qwen_cfg_.num_experts) {
            eff_top_k = static_cast<u32>(tk);
        }
    }
    // Campaign 065 Part 4b: Non-uniform per-layer top_k profile, e.g. "0-3:8,4-35:5,36-39:8"
    if (const char* prof_env = std::getenv("WININFER_MOE_TOPK_PROFILE_C065")) {
        const std::string spec(prof_env);
        size_t pos = 0;
        while (pos < spec.size()) {
            const size_t comma = spec.find(',', pos);
            const std::string tok = spec.substr(pos, (comma == std::string::npos) ? std::string::npos : (comma - pos));
            const size_t colon = tok.find(':');
            if (colon != std::string::npos) {
                const std::string range_s = tok.substr(0, colon);
                const int val = std::atoi(tok.substr(colon + 1).c_str());
                const size_t dash = range_s.find('-');
                const u32 lo = static_cast<u32>(std::atoi(range_s.c_str()));
                const u32 hi = (dash != std::string::npos) ? static_cast<u32>(std::atoi(range_s.substr(dash + 1).c_str())) : lo;
                if (l >= lo && l <= hi && val >= 1 && static_cast<u32>(val) <= qwen_cfg_.num_experts) {
                    eff_top_k = static_cast<u32>(val);
                }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    lr.moe.top_k = eff_top_k;
        lr.moe.hidden_size = qwen_cfg_.hidden_size;
        lr.moe.moe_intermediate_size = qwen_cfg_.moe_intermediate_size;
        lr.moe.shared_intermediate_size = qwen_cfg_.shared_expert_intermediate_size;
        lr.moe.norm_topk_prob = true;
        lr.moe.router_weight = router_tv.data;
        lr.moe.router_ggml_type = router_tv.type_id;
        lr.moe.gate_exps_data = gate_tv.data;
        lr.moe.gate_exps_type = gate_tv.type_id;
        lr.moe.up_exps_data = up_tv.data;
        lr.moe.up_exps_type = up_tv.type_id;
        lr.moe.down_exps_data = down_tv.data;
        lr.moe.down_exps_type = down_tv.type_id;
        lr.moe.shared_gate_data = sg_tv.data;
        lr.moe.shared_gate_type = sg_tv.type_id;
        lr.moe.shared_up_data = su_tv.data;
        lr.moe.shared_up_type = su_tv.type_id;
        lr.moe.shared_down_data = sd_tv.data;
        lr.moe.shared_down_type = sd_tv.type_id;
        lr.moe.shared_out_gate_data = sog_tv.data;
        lr.moe.shared_out_gate_type = sog_tv.type_id;
        lr.shared_gate_ref = sg_tv;
        lr.shared_up_ref = su_tv;
        lr.shared_down_ref = sd_tv;

        if (qwen_cfg_.is_full_attention_layer(l)) {
            if (!(st = resolve_ref(p + "attn_q.weight", lr.attn_q)).is_ok()) return st;
            if (!(st = resolve_ref(p + "attn_k.weight", lr.attn_k)).is_ok()) return st;
            if (!(st = resolve_ref(p + "attn_v.weight", lr.attn_v)).is_ok()) return st;
            if (!(st = resolve_ref(p + "indexer.q_proj.weight", lr.indexer_q)).is_ok()) return st;
            if (!(st = resolve_ref(p + "indexer.k_proj.weight", lr.indexer_k)).is_ok()) return st;
            if (!(st = resolve_ref(p + "attn_output.weight", lr.attn_output)).is_ok()) return st;
            if (!(st = resolve_f32(p + "attn_q_norm.weight", lr.attn_q_norm)).is_ok()) return st;
            if (!(st = resolve_f32(p + "attn_k_norm.weight", lr.attn_k_norm)).is_ok()) return st;
        } else {
            if (!(st = resolve_ref(p + "attn_qkv_gate.weight", lr.attn_qkv_gate)).is_ok()) return st;
            if (!(st = resolve_ref(p + "ssm_beta_alpha.weight", lr.ssm_beta_alpha)).is_ok()) return st;
            if (!(st = resolve_ref(p + "ssm_out.weight", lr.ssm_out)).is_ok()) return st;
            if (!(st = resolve_f32(p + "ssm_conv1d.weight", lr.ssm_conv1d)).is_ok()) return st;
            if (!(st = resolve_f32(p + "ssm_a", lr.ssm_a)).is_ok()) return st;
            if (!(st = resolve_f32(p + "ssm_dt.bias", lr.ssm_dt_bias)).is_ok()) return st;
            if (!(st = resolve_f32(p + "ssm_norm.weight", lr.ssm_norm)).is_ok()) return st;
        }

        if (qwen_cfg_.has_ple_layer(l) && model_set_.find_tensor(p + "ple_key.weight") != nullptr) {
            lr.has_ple = true;
            if (!(st = resolve_ref(p + "ple_key.weight", lr.ple_key)).is_ok()) return st;
            if (!(st = resolve_ref(p + "ple_value.weight", lr.ple_value)).is_ok()) return st;
            if (!(st = resolve_f32(p + "ple_norm_key.weight", lr.ple_nk)).is_ok()) return st;
            if (!(st = resolve_f32(p + "ple_norm_query.weight", lr.ple_nq)).is_ok()) return st;
            if (!(st = resolve_f32(p + "ple_norm_conv.weight", lr.ple_nc)).is_ok()) return st;

            TensorViewRef cv_tv;
            if (!(st = resolve_ref(p + "ple_conv1d.weight", cv_tv)).is_ok()) return st;
            const u32 hc_dim = qwen_cfg_.hc_count * qwen_cfg_.hidden_size;
            const u32 kern = qwen_cfg_.ple_conv_kernel_size;
            ple_conv1d_f32_.assign(static_cast<size_t>(kern) * hc_dim, 0.0f);
            st = dequantize_row_to_f32(cv_tv.info->type, cv_tv.data, ple_conv1d_f32_.data(), kern * hc_dim);
            if (!st.is_ok()) return st;
        }
    }

    // Campaign 053 F1 / C054 Part 0f: prefault routed-expert & dense tensors.
    // Enable with WININFER_PREFAULT_C053=1. Uses a dynamic RAM budget leaving 2.5 GiB OS headroom
    // so IDE + browser sessions still prefault hot experts instead of falling off a 20 GiB cliff.
    const char* pf_env = std::getenv("WININFER_PREFAULT_C053");
    const bool pf_enabled = (pf_env != nullptr && pf_env[0] == '1');
    u64 pf_budget_bytes = UINT64_MAX;
    bool pf_has_headroom = true;
#ifdef _WIN32
    if (pf_enabled) {
        MEMORYSTATUSEX mem{};
        mem.dwLength = sizeof(mem);
        if (GlobalMemoryStatusEx(&mem)) {
            constexpr u64 kOsReserveBytes = 4096ULL * 1024ULL * 1024ULL;
            const u64 avail = static_cast<u64>(mem.ullAvailPhys);
            if (avail <= kOsReserveBytes) {
                pf_has_headroom = false;
                diag::Logger::instance().log(diag::LogLevel::Info, "C053-F1",
                    "Skipping prefault: free physical RAM " +
                    std::to_string(avail / (1024ULL * 1024ULL)) + " MiB <= 4096 MiB OS reserve");
            } else {
                pf_budget_bytes = avail - kOsReserveBytes;
                diag::Logger::instance().log(diag::LogLevel::Info, "C053-F1",
                    "Prefault budget: " + std::to_string(pf_budget_bytes / (1024ULL * 1024ULL)) +
                    " MiB (free=" + std::to_string(avail / (1024ULL * 1024ULL)) + " MiB, reserve=4096 MiB)");
            }
        }
    }
#endif
    if (pf_enabled && pf_has_headroom) {
        const auto pf_t0 = std::chrono::steady_clock::now();
        u64 total_bytes = 0;
        u64 sink = 0;
        auto prefault_span = [&](const u8* ptr, u64 bytes) {
            if (ptr == nullptr || bytes == 0 || total_bytes >= pf_budget_bytes) return;
            const u64 rem = pf_budget_bytes - total_bytes;
            const u64 touch_bytes = (bytes < rem) ? bytes : rem;
#ifdef _WIN32
            WIN32_MEMORY_RANGE_ENTRY entry{};
            entry.VirtualAddress = const_cast<u8*>(ptr);
            entry.NumberOfBytes = static_cast<SIZE_T>(touch_bytes);
            (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#endif
            for (u64 off = 0; off < touch_bytes; off += 4096ULL) {
                sink += ptr[off];
            }
            total_bytes += touch_bytes;
        };
        auto prefault_ref = [&](const TensorViewRef& ref) {
            if (ref.data != nullptr && ref.byte_size > 0) {
                prefault_span(ref.data, ref.byte_size);
            }
        };
        auto prefault_named = [&](const std::string& name) {
            const GgufTensorInfo* info = model_set_.find_tensor(name);
            if (!info) return;
            auto vr = mmap_loader_.get_tensor_view(*info);
            if (vr.is_ok()) {
                prefault_span(vr.value().data, info->byte_size);
            }
        };
        for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            prefault_named(p + "ffn_gate_exps.weight");
            prefault_named(p + "ffn_up_exps.weight");
            prefault_named(p + "ffn_down_exps.weight");
            const auto& lr = layer_refs_[l];
            prefault_ref(lr.shared_gate_ref);
            prefault_ref(lr.shared_up_ref);
            prefault_ref(lr.shared_down_ref);
            if (qwen_cfg_.is_full_attention_layer(l)) {
                prefault_ref(lr.attn_q);
                prefault_ref(lr.attn_k);
                prefault_ref(lr.attn_v);
                prefault_ref(lr.attn_output);
            } else {
                prefault_ref(lr.attn_qkv_gate);
                prefault_ref(lr.ssm_out);
            }
        }
        const f64 pf_ms = elapsed_ms(pf_t0);
        if (sink == 0xFFFFFFFFFFFFFFFFULL) {
            diag::Logger::instance().log(diag::LogLevel::Info, "C053-F1", "sink");
        }
        diag::Logger::instance().log(diag::LogLevel::Info, "C053-F1",
            "Prefaulted " + std::to_string(total_bytes / (1024ULL * 1024ULL)) +
            " MiB in " + std::to_string(pf_ms) + " ms");
    }

    return Status::ok();
}

void Qwen4Engine::upload_selected_gpu_tensors() {
    if (!cuda_ || !cuda_->is_available()) {
        return;
    }
    u64 uploaded_bytes = 0;
    u32 uploaded_count = 0;
    struct PendingUpload {
        TensorViewRef* ref = nullptr;
        cuda::VramAllocation alloc{};
    };
    std::vector<PendingUpload> pending_uploads;
    std::vector<std::vector<u8>> transcoded_keep;
    auto try_upload = [&](TensorViewRef& ref, u64 min_free_after = 0u) -> bool {
        if (ref.data == nullptr || ref.byte_size == 0 || ref.vram.ptr != nullptr) {
            return false;
        }
        // Supported resident GPU GEMV types: F32(0), F16(1), Q8_0(8), Q4_K(12), BF16(30)
        if (ref.type_id != 0 && ref.type_id != 1 && ref.type_id != 8 && ref.type_id != 12 && ref.type_id != 30) {
            return false;
        }
        if (!cuda_->can_allocate_vram(ref.byte_size)) {
            return false;
        }
        if (min_free_after > 0u && cuda_->query_free_vram_bytes() < ref.byte_size + min_free_after) {
            return false;
        }
        auto alloc_res = cuda_->allocate_vram(ref.byte_size);
        if (!alloc_res.is_ok()) {
            return false;
        }
        // Queue H2D copies asynchronously on the backend stream and synchronize once
        // after all uploads, avoiding a full event/sync round-trip per tensor.
        Status cp = cuda_->copy_h2d_async(alloc_res.value().ptr, ref.data, ref.byte_size);
        if (!cp.is_ok()) {
            cuda_->free_vram(alloc_res.value());
            return false;
        }
        ref.vram = alloc_res.value();
        ref.vram_type_id = ref.type_id;
        pending_uploads.push_back(PendingUpload{&ref, alloc_res.value()});
        uploaded_bytes += ref.byte_size;
        ++uploaded_count;
        return true;
    };
    static const bool hc_q8_disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_HC_Q8_TRANSCODE");
        return v != nullptr && v[0] == '1';
    }();
    auto try_upload_hc_q8 = [&](TensorViewRef& ref, u64 rows, u64 cols) -> bool {
        if (hc_q8_disabled || ref.data == nullptr || ref.vram.ptr != nullptr ||
            ref.type_id != 30u || cols == 0u || (cols % 32u) != 0u) {
            return try_upload(ref);
        }
        const u64 blocks_per_row = cols / 32u;
        const u64 q8_bytes = rows * blocks_per_row * 34u;
        if (!cuda_->can_allocate_vram(q8_bytes)) {
            return try_upload(ref);
        }
        std::vector<u8> q8(static_cast<size_t>(q8_bytes));
        const u16* bf = reinterpret_cast<const u16*>(ref.data);
        u8* dst = q8.data();
        for (u64 r = 0; r < rows; ++r) {
            const u16* row_bf = bf + r * cols;
            for (u64 b = 0; b < blocks_per_row; ++b) {
                f32 x[32];
                f32 amax = 0.0f;
                for (u32 i = 0; i < 32u; ++i) {
                    const u32 bits = static_cast<u32>(row_bf[b * 32u + i]) << 16;
                    f32 v = 0.0f;
                    std::memcpy(&v, &bits, sizeof(v));
                    x[i] = v;
                    const f32 av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const f32 d = amax / 127.0f;
                const f32 id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const u16 dh = cuda::fp32_to_fp16(d);
                std::memcpy(dst, &dh, 2u);
                for (u32 i = 0; i < 32u; ++i) {
                    const i32 q = static_cast<i32>(std::lround(x[i] * id));
                    dst[2u + i] = static_cast<u8>(static_cast<i8>((std::clamp)(q, -127, 127)));
                }
                dst += 34u;
            }
        }
        auto alloc_res = cuda_->allocate_vram(q8_bytes);
        if (!alloc_res.is_ok()) {
            return try_upload(ref);
        }
        Status cp = cuda_->copy_h2d_async(alloc_res.value().ptr, q8.data(), q8_bytes);
        if (!cp.is_ok()) {
            cuda_->free_vram(alloc_res.value());
            return try_upload(ref);
        }
        ref.vram = alloc_res.value();
        ref.vram_type_id = 8u;
        pending_uploads.push_back(PendingUpload{&ref, alloc_res.value()});
        transcoded_keep.push_back(std::move(q8));
        uploaded_bytes += q8_bytes;
        ++uploaded_count;
        return true;
    };
    auto flush_uploads = [&]() -> bool {
        if (pending_uploads.empty()) return true;
        Status sync_st = cuda_->synchronize();
        if (!sync_st.is_ok()) {
            for (auto& p : pending_uploads) {
                cuda_->free_vram(p.alloc);
                p.ref->vram = cuda::VramAllocation{};
            }
            for (auto& lr : layer_refs_) {
                lr.moe.shared_gate_vram = cuda::VramAllocation{};
                lr.moe.shared_up_vram = cuda::VramAllocation{};
                lr.moe.shared_down_vram = cuda::VramAllocation{};
            }
            pending_uploads.clear();
            uploaded_bytes = 0;
            uploaded_count = 0;
            diag::Logger::instance().log(diag::LogLevel::Warn, "CUDA",
                "Async GPU tensor upload failed: " + sync_st.to_string());
            return false;
        }
        pending_uploads.clear();
        return true;
    };

    const char* c057_lm_env = std::getenv("WININFER_GPU_LMHEAD_C057");
    const bool c057_lm_only = (c057_lm_env && c057_lm_env[0] == '1');
    const char* c057_qkv_env = std::getenv("WININFER_GPU_DN_QKV_C057");
    const bool c057_dn_qkv = (c057_qkv_env && c057_qkv_env[0] == '1');

    // Priority 1: LM head (515 MiB Q8_0, >2.3x faster on GTX 1650 GDDR6)
    const char* c062_sh_env = std::getenv("WININFER_GPU_SHARED_C062");
    const bool c062_shared = (c062_sh_env && c062_sh_env[0] == '1');
    if (c057_lm_only && !c057_dn_qkv) {
        // Pack all resident tensors into a single 256B-aligned VRAM slab to eliminate
        // WDDM 2 MiB-slab fragmentation (~160 MiB saved across ~320 tensors).
        struct StagedSlice {
            TensorViewRef* ref = nullptr;
            const void* src = nullptr;
            u64 bytes = 0;
            u64 offset = 0;
            u32 gpu_type = 0;
            bool is_shared_gate = false;
            bool is_shared_up = false;
            bool is_shared_down = false;
            LayerTensorRefs* lr = nullptr;
        };
        std::vector<StagedSlice> staged;
        u64 cursor = 0u;
        auto align256 = [](u64 n) -> u64 { return (n + 255ULL) & ~255ULL; };
        const bool dn_on = (std::getenv("WININFER_GPU_DELTANET_C064") != nullptr &&
                            std::getenv("WININFER_GPU_DELTANET_C064")[0] == '1');
        const char* mtp_out_cpu_env = std::getenv("WININFER_MTP_OUT_CPU");
        const char* mtp_share_dis_env = std::getenv("WININFER_DISABLE_MTP_SHARE_LMHEAD");
        const bool mtp_share_lmhead = c057_lm_only &&
                                      !(mtp_share_dis_env != nullptr && mtp_share_dis_env[0] == '1') &&
                                      !(mtp_out_cpu_env != nullptr && mtp_out_cpu_env[0] == '1');
        // When MTP reuses base output_weight_ref_.vram (same frozen Qwen4 lm_head in higher-precision Q8_0),
        // no extra 274 MiB VRAM allocation is needed for MTP output.weight.
        const bool mtp_out_on_gpu = (!cfg_.mtp_model_path.empty() &&
                                     !mtp_share_lmhead &&
                                     !(mtp_out_cpu_env != nullptr && mtp_out_cpu_env[0] == '1'));
        const char* attn_res_env = std::getenv("WININFER_ATTN_RESERVE_MB");
        const u64 os_margin_mb = (attn_res_env != nullptr)
            ? static_cast<u64>((std::max)(0, std::atoi(attn_res_env)))
            : (mtp_out_on_gpu ? (274ULL + 16ULL + 128ULL) : 128ULL);
        const u64 min_free_reserve =
            ((dn_on ? (1286ULL + 28ULL) : 0ULL) + os_margin_mb) * 1024ULL * 1024ULL;
        const u64 free_now = cuda_->query_free_vram_bytes();
        const u64 budget_now = cuda_->vram_remaining_budget_bytes();
        auto stage_raw = [&](TensorViewRef& ref, const void* src, u64 bytes, u32 gpu_type,
                             bool check_free, LayerTensorRefs* lr_ptr = nullptr,
                             bool sg = false, bool su = false, bool sd = false) -> bool {
            if (src == nullptr || bytes == 0u || ref.vram.ptr != nullptr) return false;
            const u64 next_cursor = cursor + align256(bytes);
            if (next_cursor > budget_now) return false;
            if (check_free && free_now < next_cursor + min_free_reserve) return false;
            StagedSlice s{};
            s.ref = &ref;
            s.src = src;
            s.bytes = bytes;
            s.offset = cursor;
            s.gpu_type = gpu_type;
            s.lr = lr_ptr;
            s.is_shared_gate = sg;
            s.is_shared_up = su;
            s.is_shared_down = sd;
            staged.push_back(s);
            cursor = next_cursor;
            return true;
        };
        auto stage_ref = [&](TensorViewRef& ref, bool check_free,
                             LayerTensorRefs* lr_ptr = nullptr,
                             bool sg = false, bool su = false, bool sd = false) -> bool {
            if (ref.data == nullptr || ref.byte_size == 0u) return false;
            if (ref.type_id != 0 && ref.type_id != 1 && ref.type_id != 8 && ref.type_id != 12 && ref.type_id != 30) {
                return false;
            }
            return stage_raw(ref, ref.data, ref.byte_size, ref.type_id, check_free, lr_ptr, sg, su, sd);
        };
        auto stage_hc_q8 = [&](TensorViewRef& ref, u64 rows, u64 cols) -> bool {
            if (hc_q8_disabled || ref.data == nullptr || ref.type_id != 30u ||
                cols == 0u || (cols % 32u) != 0u) {
                return stage_ref(ref, false);
            }
            const u64 blocks_per_row = cols / 32u;
            const u64 q8_bytes = rows * blocks_per_row * 34u;
            std::vector<u8> q8(static_cast<size_t>(q8_bytes));
            const u16* bf = reinterpret_cast<const u16*>(ref.data);
            u8* dst = q8.data();
            for (u64 r = 0; r < rows; ++r) {
                const u16* row_bf = bf + r * cols;
                for (u64 b = 0; b < blocks_per_row; ++b) {
                    f32 x[32];
                    f32 amax = 0.0f;
                    for (u32 i = 0; i < 32u; ++i) {
                        const u32 bits = static_cast<u32>(row_bf[b * 32u + i]) << 16;
                        f32 v = 0.0f;
                        std::memcpy(&v, &bits, sizeof(v));
                        x[i] = v;
                        const f32 av = std::fabs(v);
                        if (av > amax) amax = av;
                    }
                    const f32 d = amax / 127.0f;
                    const f32 id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const u16 dh = cuda::fp32_to_fp16(d);
                    std::memcpy(dst, &dh, 2u);
                    for (u32 i = 0; i < 32u; ++i) {
                        const i32 q = static_cast<i32>(std::lround(x[i] * id));
                        dst[2u + i] = static_cast<u8>(static_cast<i8>((std::clamp)(q, -127, 127)));
                    }
                    dst += 34u;
                }
            }
            transcoded_keep.push_back(std::move(q8));
            if (stage_raw(ref, transcoded_keep.back().data(), q8_bytes, 8u, false)) {
                return true;
            }
            transcoded_keep.pop_back();
            return stage_ref(ref, false);
        };

        struct NormSlice {
            cuda::VramAllocation* dst = nullptr;
            const void* src = nullptr;
            u64 bytes = 0;
            u64 offset = 0;
        };
        std::vector<NormSlice> norm_staged;
        stage_ref(output_weight_ref_, false);

        if (c062_shared) {
            for (auto& lr : layer_refs_) {
                const size_t mark = staged.size();
                const u64 cursor_mark = cursor;
                if (!(stage_ref(lr.shared_gate_ref, false, &lr, true, false, false) &&
                      stage_ref(lr.shared_up_ref, false, &lr, false, true, false) &&
                      stage_ref(lr.shared_down_ref, false, &lr, false, false, true))) {
                    staged.resize(mark);
                    cursor = cursor_mark;
                }
            }
        }
        const char* c066_hc_env = std::getenv("WININFER_GPU_HC_C066");
        const bool c066_hc = (c066_hc_env && c066_hc_env[0] == '1');
        const char* c066_attn_env = std::getenv("WININFER_GPU_ATTN_C066");
        const bool c066_attn = (c066_attn_env == nullptr || c066_attn_env[0] != '0');
        const u64 hc_dim = static_cast<u64>(qwen_cfg_.hc_count) * qwen_cfg_.hidden_size;
        const u64 hc_lr = qwen_cfg_.hc_lowrank;
        const u64 hc_dn_rows = hc_lr + qwen_cfg_.hc_count;
        if (c066_hc) {
            for (auto& lr : layer_refs_) {
                stage_ref(lr.hc_attn_down, false);
                stage_ref(lr.hc_attn_up, false);
            }
            for (auto& lr : layer_refs_) {
                stage_hc_q8(lr.hc_ffn_down, hc_dn_rows, hc_dim);
                stage_hc_q8(lr.hc_ffn_up, hc_dim, hc_lr);
            }
            stage_hc_q8(output_hc_down_ref_, hc_lr, hc_dim);
            stage_hc_q8(output_hc_up_ref_, hc_dim, hc_lr);
            const u64 hc_norm_bytes = hc_dim * sizeof(f32);
            auto stage_norm = [&](const f32* ptr, cuda::VramAllocation& dst) {
                if (ptr == nullptr) return;
                const u64 next_cursor = cursor + align256(hc_norm_bytes);
                if (next_cursor > budget_now) return;
                norm_staged.push_back(NormSlice{&dst, ptr, hc_norm_bytes, cursor});
                cursor = next_cursor;
            };
            for (auto& lr : layer_refs_) {
                stage_norm(lr.hc_attn_norm, lr.hc_attn_norm_vram);
                stage_norm(lr.hc_ffn_norm, lr.hc_ffn_norm_vram);
            }
            stage_norm(output_hc_norm_ptr_, output_hc_norm_vram_);
        }
        u32 attn_uploaded = 0u;
        if (c066_attn) {
            for (auto& lr : layer_refs_) {
                if (stage_ref(lr.attn_q, true)) ++attn_uploaded;
                if (stage_ref(lr.attn_output, true)) ++attn_uploaded;
                if (stage_ref(lr.attn_k, true)) ++attn_uploaded;
                if (stage_ref(lr.attn_v, true)) ++attn_uploaded;
            }
        }
        if (cursor > 0u) {
            auto arena_res = cuda_->allocate_vram(cursor);
            if (!arena_res.is_ok()) {
                diag::Logger::instance().log(diag::LogLevel::Warn, "CUDA",
                    "Resident arena allocation failed: " + arena_res.status().to_string());
                return;
            }
            resident_arena_ = arena_res.value();
            u8* base = static_cast<u8*>(resident_arena_.ptr);
            bool copy_ok = true;
            for (const auto& s : staged) {
                if (!cuda_->copy_h2d_async(base + s.offset, s.src, s.bytes).is_ok()) {
                    copy_ok = false;
                    break;
                }
            }
            if (copy_ok) {
                for (const auto& ns : norm_staged) {
                    if (!cuda_->copy_h2d_async(base + ns.offset, ns.src, ns.bytes).is_ok()) {
                        copy_ok = false;
                        break;
                    }
                }
            }
            if (copy_ok) {
                copy_ok = cuda_->synchronize().is_ok();
            }
            if (!copy_ok) {
                cuda_->free_vram(resident_arena_);
                return;
            }
            for (const auto& ns : norm_staged) {
                *ns.dst = cuda::VramAllocation{base + ns.offset, ns.bytes};
                uploaded_bytes += ns.bytes;
                ++uploaded_count;
            }
            for (const auto& s : staged) {
                cuda::VramAllocation slice{base + s.offset, s.bytes};
                s.ref->vram = slice;
                s.ref->vram_type_id = s.gpu_type;
                s.ref->vram_is_slice = true;
                if (s.lr != nullptr) {
                    if (s.is_shared_gate) s.lr->moe.shared_gate_vram = slice;
                    if (s.is_shared_up) s.lr->moe.shared_up_vram = slice;
                    if (s.is_shared_down) s.lr->moe.shared_down_vram = slice;
                }
                uploaded_bytes += s.bytes;
                ++uploaded_count;
            }
        }
        std::string mode = c062_shared ? "C062_LMHEAD_SHARED" : "C057_LMHEAD_ONLY";
        if (c066_hc) mode += hc_q8_disabled ? "+C066_HC" : "+C066_HC_Q8";
        if (attn_uploaded > 0u) mode += "+C066_ATTN(" + std::to_string(attn_uploaded) + ")";
        diag::Logger::instance().log(diag::LogLevel::Info, "CUDA",
            "Uploaded " + std::to_string(uploaded_count) + " resident tensors (" +
            std::to_string(uploaded_bytes / (1024ULL * 1024ULL)) + " MiB arena / budget " +
            std::to_string(cuda_->vram_budget_bytes() / (1024ULL * 1024ULL)) + " MiB, free_vram=" +
            std::to_string(cuda_->query_free_vram_bytes() / (1024ULL * 1024ULL)) + " MiB, mode=" + mode + ")");
        return;
    }
    try_upload(output_weight_ref_);
    // Priority 2: DeltaNet attn_qkv_gate (30 x 25.5 MiB = 765 MiB Q8_0)
    for (auto& lr : layer_refs_) {
        try_upload(lr.attn_qkv_gate);
    }
    if (c057_dn_qkv) {
        for (auto& lr : layer_refs_) {
            try_upload(lr.attn_q);
        }
        if (!flush_uploads()) return;
        diag::Logger::instance().log(diag::LogLevel::Info, "CUDA",
            "Uploaded " + std::to_string(uploaded_count) + " resident tensors (" +
            std::to_string(uploaded_bytes / (1024ULL * 1024ULL)) + " MiB / budget " +
            std::to_string(cuda_->vram_budget_bytes() / (1024ULL * 1024ULL)) + " MiB, mode=C057_DN_QKV)");
        return;
    }
    // Priority 3: DeltaNet ssm_out (30 x 8.5 MiB = 255 MiB Q8_0)
    for (auto& lr : layer_refs_) {
        try_upload(lr.ssm_out);
    }
    // Priority 4: Sparse Attention Q & Output (10 x 25.5 MiB = 255 MiB Q8_0)
    for (auto& lr : layer_refs_) {
        try_upload(lr.attn_q);
        try_upload(lr.attn_output);
    }

    const std::string& pol = cfg_.gpu_residency_policy;
    const char* gv2_env = std::getenv("WININFER_GPU_DENSE_V2_C056");
    const bool gv2 = (gv2_env && gv2_env[0] == '1');
    // Adaptive policy: when MTP is enabled, reserve VRAM headroom for mtp output.weight (Q4_0)
    // so draft latency stays ~540 ms instead of falling back to CPU (~850 ms).
    const bool use_auto_non_mtp = (pol == "auto" && cfg_.mtp_model_path.empty());
    const bool upload_hc_q8 = (pol == "hc_q8" || pol == "hc_all" || use_auto_non_mtp || gv2);
    const bool upload_hc_bf16 = (pol == "hc_all" || use_auto_non_mtp || gv2);

    // Priority 5: Hyper-Connection Attention projections (40 x 4.28 MiB = 171.3 MiB Q8_0)
    if (upload_hc_q8) {
        for (auto& lr : layer_refs_) {
            try_upload(lr.hc_attn_down);
            try_upload(lr.hc_attn_up);
        }
    }
    // Priority 6: Hyper-Connection FFN & Output projections (~330.5 MiB BF16)
    if (upload_hc_bf16) {
        for (auto& lr : layer_refs_) {
            try_upload(lr.hc_ffn_down);
            try_upload(lr.hc_ffn_up);
        }
        try_upload(output_hc_down_ref_);
        try_upload(output_hc_up_ref_);
    }
    // Priority 7 (Campaign 007 / C056): Shared expert Q8_0 weights (40 x 3.19 MiB = 127.5 MiB) for concurrent GPU overlap
    if ((cfg_.enable_shared_gpu_overlap && cfg_.mtp_model_path.empty()) || gv2) {
        for (auto& lr : layer_refs_) {
            if (try_upload(lr.shared_gate_ref) && try_upload(lr.shared_up_ref) && try_upload(lr.shared_down_ref)) {
                lr.moe.shared_gate_vram = lr.shared_gate_ref.vram;
                lr.moe.shared_up_vram = lr.shared_up_ref.vram;
                lr.moe.shared_down_vram = lr.shared_down_ref.vram;
            }
        }
    }

    if (!flush_uploads()) return;
    diag::Logger::instance().log(diag::LogLevel::Info, "CUDA",
        "Uploaded " + std::to_string(uploaded_count) + " resident tensors (" +
        std::to_string(uploaded_bytes / (1024ULL * 1024ULL)) + " MiB / budget " +
        std::to_string(cuda_->vram_budget_bytes() / (1024ULL * 1024ULL)) + " MiB, policy=" + pol + ")");
}

void Qwen4Engine::reset_state() {
    clear_prefix_snapshot();
    for (auto& st : deltanet_states_) {
        st.reset();
    }
    for (auto& kv : kv_states_) {
        kv.reset();
    }
    if (kv_hierarchy_.is_initialized()) {
        (void)kv_hierarchy_.truncate(0);
    }
    if (mtp_loaded_) {
        mtp_kv_state_.reset();
    }
    if (expert_predictor_.active()) {
        expert_predictor_.reset();
    }
    if (expert_cache_.enabled()) {
        expert_cache_.reset();
    }
    token_history_.clear();
    std::fill(ple_conv_buf_.begin(), ple_conv_buf_.end(), 0.0f);
    ple_conv_pos_ = 0;
    gpu_dn_states_synced_ = false;
    cpu_ops_ = 0;
    gpu_ops_ = 0;
    active_profile_ = RuntimeProfile{};
    profiling_decode_phase_ = false;
    moe_ws_.reset_profile_timers();
    moe_ws_.profile_timing = false;
}

void Qwen4Engine::clear_prefix_snapshot() {
    prefix_cache_ = SessionPrefixCache{};
}

const Qwen4Engine::PrefixCheckpoint* Qwen4Engine::find_prefix_checkpoint(const std::string& session_key,
                                                                       const std::vector<u32>& prompt_ids,
                                                                       bool track_mtp_prefill) const {
    if (session_key.empty() || prefix_cache_.session_key != session_key) return nullptr;
    if (dflash2_loaded_ || kv_hierarchy_.is_initialized()) return nullptr;
    if (prefix_cache_.mtp_valid != track_mtp_prefill) return nullptr;

    const size_t lim = (std::min)(prefix_cache_.prompt_ids.size(), prompt_ids.size());
    size_t lcp = 0;
    while (lcp < lim && prefix_cache_.prompt_ids[lcp] == prompt_ids[lcp]) {
        ++lcp;
    }
    for (auto it = prefix_cache_.checkpoints.rbegin(); it != prefix_cache_.checkpoints.rend(); ++it) {
        const u32 boundary = it->boundary;
        // At least one prompt token must still be processed to produce logits.
        if (boundary == 0 || boundary > lcp || boundary >= prompt_ids.size()) continue;
        bool resident = !track_mtp_prefill || mtp_kv_state_.seq_len >= boundary - 1u;
        for (u32 l = 0; resident && l < qwen_cfg_.num_hidden_layers; ++l) {
            resident = !qwen_cfg_.is_full_attention_layer(l) || kv_states_[l].seq_len >= boundary;
        }
        if (resident) return &*it;
    }
    return nullptr;
}

std::vector<u32> Qwen4Engine::plan_prefix_checkpoints(const std::vector<u32>& prompt_ids, u32 reused) const {
    const u32 n = static_cast<u32>(prompt_ids.size());
    std::vector<u32> headers;  // position just after each <|im_start|>
    for (u32 i = 0; im_start_found_ && i + 1u < n; ++i) {
        if (prompt_ids[i] == im_start_token_id_) headers.push_back(i + 1u);
    }

    std::vector<u32> wanted;  // priority order
    if (!headers.empty()) wanted.push_back(headers.back());             // next turn appends here
    if (headers.size() >= 2u) {
        wanted.push_back(headers[1]);                                    // end of the system prompt
        wanted.push_back(headers[headers.size() - 2u]);                  // previous turn
    }
    wanted.push_back(static_cast<u32>(3ULL * n / 4u));
    wanted.push_back(n / 2u);

    constexpr u32 kMinSpacing = 256u;
    std::vector<u32> plan;
    for (const u32 pos : wanted) {
        if (pos <= reused || pos >= n || plan.size() >= kMaxPrefixCheckpoints) continue;
        const bool near_existing = std::any_of(plan.begin(), plan.end(), [&](u32 p) {
            return (p > pos ? p - pos : pos - p) < kMinSpacing;
        });
        if (!near_existing) plan.push_back(pos);
    }
    std::sort(plan.begin(), plan.end());
    return plan;
}

bool Qwen4Engine::capture_prefix_checkpoint(PrefixCheckpoint& checkpoint, u32 boundary) {
    const u32 hc_dim = qwen_cfg_.hc_count * qwen_cfg_.hidden_size;
    if (boundary == 0 || token_history_.size() != boundary || streams_.size() < hc_dim) return false;

    checkpoint.boundary = boundary;
    checkpoint.token_history = token_history_;
    checkpoint.ple_conv_buf = ple_conv_buf_;
    checkpoint.ple_conv_pos = ple_conv_pos_;
    checkpoint.streams.assign(streams_.begin(), streams_.begin() + hc_dim);
    checkpoint.deltanet.resize(qwen_cfg_.num_hidden_layers);

    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        if (qwen_cfg_.is_full_attention_layer(l)) continue;
        const auto& src = deltanet_states_[l];
        auto& dst = checkpoint.deltanet[l];
#ifdef WININFER_ENABLE_CUDA
        if (gpu_dn_ && gpu_dn_->is_ready() && gpu_dn_states_synced_) {
            dst.recurrent_state.resize(src.recurrent_state.size());
            dst.conv_buffer.resize(src.conv_buffer.size());
            u32 cpos = src.conv_pos;
            if (!gpu_dn_->download_state(layer_to_dn_idx_[l],
                                         dst.recurrent_state.data(),
                                         dst.conv_buffer.data(),
                                         cpos)) {
                return false;
            }
            dst.conv_pos = cpos;
            dst.step_count = src.step_count;
            continue;
        }
#endif
        dst.conv_buffer = src.conv_buffer;
        dst.recurrent_state = src.recurrent_state;
        dst.conv_pos = src.conv_pos;
        dst.step_count = src.step_count;
    }
    return true;
}

void Qwen4Engine::commit_prefix_checkpoints(std::vector<PrefixCheckpoint>&& pending) {
    auto& list = prefix_cache_.checkpoints;
    for (auto& checkpoint : pending) {
        list.push_back(std::move(checkpoint));
    }
    std::sort(list.begin(), list.end(), [](const PrefixCheckpoint& a, const PrefixCheckpoint& b) {
        return a.boundary < b.boundary;
    });
    // Over budget: drop the interior checkpoint whose neighbours are closest, keeping them spread out.
    while (list.size() > kMaxPrefixCheckpoints) {
        size_t drop = 1;
        u32 smallest = UINT32_MAX;
        for (size_t i = 1; i + 1 < list.size(); ++i) {
            const u32 gap = list[i + 1].boundary - list[i - 1].boundary;
            if (gap < smallest) {
                smallest = gap;
                drop = i;
            }
        }
        list.erase(list.begin() + static_cast<std::ptrdiff_t>(drop));
    }
}

void Qwen4Engine::restore_prefix_checkpoint(const PrefixCheckpoint& checkpoint) {
    const u32 boundary = checkpoint.boundary;
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        if (qwen_cfg_.is_full_attention_layer(l)) {
            kv_states_[l].truncate(boundary);
            continue;
        }
        auto& dst = deltanet_states_[l];
        const auto& src = checkpoint.deltanet[l];
        if (dst.conv_buffer.size() == src.conv_buffer.size()) {
            std::memcpy(dst.conv_buffer.data(), src.conv_buffer.data(), dst.conv_buffer.size() * sizeof(f32));
        }
        if (dst.recurrent_state.size() == src.recurrent_state.size()) {
            std::memcpy(dst.recurrent_state.data(), src.recurrent_state.data(), dst.recurrent_state.size() * sizeof(f32));
        }
        dst.conv_pos = src.conv_pos;
        dst.step_count = src.step_count;
    }
    if (mtp_loaded_ && boundary > 0) {
        mtp_kv_state_.truncate(boundary - 1u);
    }
    token_history_ = checkpoint.token_history;
    if (ple_conv_buf_.size() == checkpoint.ple_conv_buf.size()) {
        ple_conv_buf_ = checkpoint.ple_conv_buf;
    }
    ple_conv_pos_ = checkpoint.ple_conv_pos;
    if (streams_.size() == checkpoint.streams.size()) {
        streams_ = checkpoint.streams;
    }
    if (expert_predictor_.active()) expert_predictor_.reset();
    if (expert_cache_.enabled()) expert_cache_.reset();
    gpu_dn_states_synced_ = false;
    cpu_ops_ = 0;
    gpu_ops_ = 0;
    active_profile_ = RuntimeProfile{};
    profiling_decode_phase_ = false;
    moe_ws_.reset_profile_timers();
    moe_ws_.profile_timing = false;
}

Status Qwen4Engine::gemv_tensor_ref(const TensorViewRef& ref, const f32* x, f32* y, u64 rows, u64 cols) {
    if (ref.data == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null tensor view ref");
    }
    if (ref.vram.ptr != nullptr && cuda_ && cuda_->is_available()) {
        gpu_ops_ += 1;
        return cuda_->gemv_resident_sync(
            ref.vram, ref.gpu_type_id(), x, y, static_cast<u32>(rows), static_cast<u32>(cols));
    }
    cpu_ops_ += 1;
    return cpu::gemv_quant_avx2(*pool_, ref.type_id, ref.data, x, y, rows, cols);
}

Status Qwen4Engine::gemm_tensor_ref(
    const TensorViewRef& ref,
    const f32* x_batch,
    f32* y_batch,
    u64 batch_m,
    u64 rows,
    u64 cols) {
    if (batch_m == 1) {
        return gemv_tensor_ref(ref, x_batch, y_batch, rows, cols);
    }
    if (ref.data == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null tensor view ref");
    }
    if (ref.vram.ptr != nullptr && cuda_ && cuda_->is_available()) {
        gpu_ops_ += batch_m;
        if (batch_m <= cuda::CudaBackend::kMaxBatchGemmM) {
            return cuda_->gemm_resident_batch_sync(
                ref.vram, ref.gpu_type_id(), x_batch, y_batch,
                static_cast<u32>(batch_m), static_cast<u32>(rows), static_cast<u32>(cols));
        }
        for (u64 off = 0; off < batch_m; off += cuda::CudaBackend::kMaxBatchGemmM) {
            const u32 sub = static_cast<u32>((std::min<u64>)(cuda::CudaBackend::kMaxBatchGemmM, batch_m - off));
            Status sst = cuda_->gemm_resident_batch_sync(
                ref.vram, ref.gpu_type_id(),
                x_batch + off * cols,
                y_batch + off * rows,
                sub, static_cast<u32>(rows), static_cast<u32>(cols));
            if (!sst.is_ok()) return sst;
        }
        return Status::ok();
    }
    cpu_ops_ += batch_m;
    const bool collect = cfg_.gemm_config.stats_enabled || cfg_.enable_profile || cfg_.prefill_stats;
    cpu::GemmStats gs{};
    const Status st = cpu::gemm_quant_avx2_ex(
        *pool_, ref.type_id, ref.data, x_batch, y_batch, batch_m, rows, cols,
        cfg_.gemm_config, collect ? &gs : nullptr);
    if (collect && gs.q4k_calls > 0) {
        active_profile_.gemm_q4k_calls += gs.q4k_calls;
        active_profile_.gemm_tiled_calls += gs.tiled_calls;
        active_profile_.gemm_q8k_quant_ms += static_cast<f64>(gs.q8k_quant_ns) * 1.0e-6;
        active_profile_.gemm_q4k_kernel_ms += static_cast<f64>(gs.q4k_kernel_ns) * 1.0e-6;
        active_profile_.gemm_q4k_weight_bytes += gs.q4k_weight_bytes;
        active_profile_.gemm_q8k_bytes += gs.q8k_bytes;
    }
    return st;
}

Status Qwen4Engine::load_mtp(const std::filesystem::path& mtp_path) {
    auto ms_res = GgufModelSet::open({mtp_path});
    if (!ms_res.is_ok()) {
        return ms_res.status();
    }
    mtp_model_set_ = std::move(ms_res.value());

    // Validate architecture/dimension parity against loaded base model
    if (!mtp_model_set_.shards().empty()) {
        const auto& md = mtp_model_set_.shards()[0].metadata();
        auto check_u32 = [&](const char* key, u32 expected) -> Status {
            auto it = md.find(key);
            if (it == md.end()) return Status::ok();
            auto uv = it->second.as_uint();
            if (uv && static_cast<u32>(*uv) != expected) {
                return Status::error(StatusCode::IntegrityError,
                    std::string("MTP metadata mismatch for ") + key +
                    ": got " + std::to_string(*uv) + ", expected " + std::to_string(expected));
            }
            return Status::ok();
        };
        Status st;
        if (!(st = check_u32("qwen4exp.embedding_length", qwen_cfg_.hidden_size)).is_ok()) return st;
        if (!(st = check_u32("qwen4exp.hyper_connection.count", qwen_cfg_.hc_count)).is_ok()) return st;
        if (!(st = check_u32("qwen4exp.expert_count", qwen_cfg_.num_experts)).is_ok()) return st;
        if (!(st = check_u32("qwen4exp.expert_used_count", qwen_cfg_.num_experts_per_tok)).is_ok()) return st;
        if (!(st = check_u32("tokenizer.ggml.eos_token_id", tokenizer_.eos_token_id())).is_ok()) return st;
    }

    auto map_res = MappedModelLoader::open(mtp_model_set_, 0);
    if (!map_res.is_ok()) {
        return map_res.status();
    }
    mtp_mmap_loader_ = std::move(map_res.value());

    auto resolve_mtp_ref = [this](const std::string& name, TensorViewRef& out) -> Status {
        const GgufTensorInfo* info = mtp_model_set_.find_tensor(name);
        if (!info) return Status::error(StatusCode::IntegrityError, "Missing MTP tensor: " + name);
        auto v = mtp_mmap_loader_.get_tensor_view(*info);
        if (!v.is_ok()) return v.status();
        out.info = info;
        out.data = v.value().data;
        out.byte_size = info->byte_size;
        out.type_id = static_cast<u32>(info->type);
        return Status::ok();
    };
    auto resolve_mtp_f32 = [&](const std::string& name, const f32*& ptr) -> Status {
        TensorViewRef tv;
        Status st = resolve_mtp_ref(name, tv);
        if (!st.is_ok()) return st;
        ptr = reinterpret_cast<const f32*>(tv.data);
        return Status::ok();
    };

    const std::string p = "blk." + std::to_string(qwen_cfg_.num_hidden_layers) + ".";
    Status st;
    if (!(st = resolve_mtp_f32(p + "nextn.enorm.weight", mtp_refs_.enorm)).is_ok()) return st;
    if (!(st = resolve_mtp_f32(p + "nextn.hnorm.weight", mtp_refs_.hnorm)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "nextn.eh_proj.weight", mtp_refs_.eh_proj)).is_ok()) return st;
    if (!(st = resolve_mtp_f32(p + "nextn.hc_head_norm.weight", mtp_refs_.hc_head_norm)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "nextn.hc_head_down.weight", mtp_refs_.hc_head_down)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "nextn.hc_head_up.weight", mtp_refs_.hc_head_up)).is_ok()) return st;
    if (!(st = resolve_mtp_ref("output.weight", mtp_refs_.output_weight)).is_ok()) return st;
    if (!(st = resolve_mtp_ref("token_embd.weight", mtp_refs_.token_embd)).is_ok()) return st;
    mtp_refs_.token_embd_row_bytes = cpu::ggml_row_bytes(mtp_refs_.token_embd.type_id, qwen_cfg_.hidden_size);

    LayerTensorRefs& lr = mtp_refs_.layer;
    if (!(st = resolve_mtp_f32(p + "hc_attn_norm.weight", lr.hc_attn_norm)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "hc_attn_down_inject.weight", lr.hc_attn_down)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "hc_attn_up.weight", lr.hc_attn_up)).is_ok()) return st;
    if (!(st = resolve_mtp_f32(p + "hc_ffn_norm.weight", lr.hc_ffn_norm)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "hc_ffn_down_inject.weight", lr.hc_ffn_down)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "hc_ffn_up.weight", lr.hc_ffn_up)).is_ok()) return st;

    if (!(st = resolve_mtp_ref(p + "attn_q.weight", lr.attn_q)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "attn_k.weight", lr.attn_k)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "attn_v.weight", lr.attn_v)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "indexer.q_proj.weight", lr.indexer_q)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "indexer.k_proj.weight", lr.indexer_k)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "attn_output.weight", lr.attn_output)).is_ok()) return st;
    if (!(st = resolve_mtp_f32(p + "attn_q_norm.weight", lr.attn_q_norm)).is_ok()) return st;
    if (!(st = resolve_mtp_f32(p + "attn_k_norm.weight", lr.attn_k_norm)).is_ok()) return st;

    TensorViewRef router_tv, gate_tv, up_tv, down_tv, sg_tv, su_tv, sd_tv, sog_tv;
    if (!(st = resolve_mtp_ref(p + "ffn_gate_inp.weight", router_tv)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "ffn_gate_exps.weight", gate_tv)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "ffn_up_exps.weight", up_tv)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "ffn_down_exps.weight", down_tv)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "ffn_gate_shexp.weight", sg_tv)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "ffn_up_shexp.weight", su_tv)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "ffn_down_shexp.weight", sd_tv)).is_ok()) return st;
    if (!(st = resolve_mtp_ref(p + "ffn_gate_inp_shexp.weight", sog_tv)).is_ok()) return st;

    lr.moe.num_experts = qwen_cfg_.num_experts;
    u32 eff_top_k = qwen_cfg_.num_experts_per_tok;
    if (const char* tk_env = std::getenv("WININFER_MOE_TOPK_C058")) {
        const int tk = std::atoi(tk_env);
        if (tk >= 1 && static_cast<u32>(tk) <= qwen_cfg_.num_experts) {
            eff_top_k = static_cast<u32>(tk);
        }
    }
    lr.moe.top_k = eff_top_k;
    lr.moe.hidden_size = qwen_cfg_.hidden_size;
    lr.moe.moe_intermediate_size = qwen_cfg_.moe_intermediate_size;
    lr.moe.shared_intermediate_size = qwen_cfg_.shared_expert_intermediate_size;
    lr.moe.norm_topk_prob = true;
    lr.moe.router_weight = router_tv.data;
    lr.moe.router_ggml_type = router_tv.type_id;
    lr.moe.gate_exps_data = gate_tv.data;
    lr.moe.gate_exps_type = gate_tv.type_id;
    lr.moe.up_exps_data = up_tv.data;
    lr.moe.up_exps_type = up_tv.type_id;
    lr.moe.down_exps_data = down_tv.data;
    lr.moe.down_exps_type = down_tv.type_id;
    lr.moe.shared_gate_data = sg_tv.data;
    lr.moe.shared_gate_type = sg_tv.type_id;
    lr.moe.shared_up_data = su_tv.data;
    lr.moe.shared_up_type = su_tv.type_id;
    lr.moe.shared_down_data = sd_tv.data;
    lr.moe.shared_down_type = sd_tv.type_id;
    lr.moe.shared_out_gate_data = sog_tv.data;
    lr.moe.shared_out_gate_type = sog_tv.type_id;

    if (!(st = mtp_kv_state_.init(
            cfg_.max_seq_len,
            qwen_cfg_.num_key_value_heads,
            qwen_cfg_.head_dim,
            qwen_cfg_.indexer_kv_heads,
            qwen_cfg_.indexer_head_dim)).is_ok()) {
        return st;
    }

    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc_dim = qwen_cfg_.hc_count * hs;
    mtp_streams_.assign(hc_dim, 0.0f);
    mtp_h_cur_.assign(hc_dim, 0.0f);
    mtp_h_tmp_.assign(hc_dim, 0.0f);
    mtp_h_next_.assign(hc_dim, 0.0f);
    mtp_enorm_buf_.assign(hs, 0.0f);
    mtp_eh_in_buf_.assign(2u * hs, 0.0f);
    mtp_eh_batch_buf_.assign(static_cast<size_t>(qwen_cfg_.hc_count) * 2u * hs, 0.0f);
    mtp_eh_e_out_buf_.assign(hs, 0.0f);
    mtp_logits_.assign(qwen_cfg_.vocab_size, 0.0f);
    const u32 k_drafts = (std::max<u32>)(1u, cfg_.mtp_draft_steps);
    mtp_verify_logits_.assign(static_cast<size_t>(k_drafts + 1u) * qwen_cfg_.vocab_size, 0.0f);
    allocate_mtp_checkpoints(k_drafts);

    // Optionally upload MTP LM head & QSA tensors if VRAM budget AND real free VRAM remain
    if (cuda_ && cuda_->is_available()) {
        const char* mtp_out_cpu_env = std::getenv("WININFER_MTP_OUT_CPU");
        const bool mtp_out_cpu = (mtp_out_cpu_env != nullptr && mtp_out_cpu_env[0] == '1');
        const char* mtp_share_dis_env = std::getenv("WININFER_DISABLE_MTP_SHARE_LMHEAD");
        const bool can_share_base_lm_head =
            !(mtp_share_dis_env != nullptr && mtp_share_dis_env[0] == '1') &&
            !mtp_out_cpu &&
            output_weight_ref_.vram.ptr != nullptr &&
            output_weight_ref_.info != nullptr &&
            mtp_refs_.output_weight.info != nullptr &&
            output_weight_ref_.info->dims == mtp_refs_.output_weight.info->dims;
        const char* mtp_res_env = std::getenv("WININFER_MTP_FREE_RESERVE_MB");
        const u64 mtp_free_reserve = static_cast<u64>(
            (mtp_res_env != nullptr) ? (std::max)(0, std::atoi(mtp_res_env)) : 128) * 1024ULL * 1024ULL;
        std::vector<TensorViewRef*> uploaded_mtp;
        auto try_up_mtp = [&](TensorViewRef& r) {
            // CUDA resident GEMV kernels: F32, F16, Q4_0, Q8_0, Q4_K, BF16. Other formats stay on CPU.
            const bool gpu_type = r.type_id == 0 || r.type_id == 1 || r.type_id == 2 || r.type_id == 8 ||
                                  r.type_id == 12 || r.type_id == 30;
            if (gpu_type && r.data && r.byte_size > 0 && !r.vram.ptr &&
                cuda_->can_allocate_vram(r.byte_size) &&
                cuda_->query_free_vram_bytes() >= r.byte_size + mtp_free_reserve) {
                auto a = cuda_->allocate_vram(r.byte_size);
                if (a.is_ok()) {
                    if (cuda_->copy_h2d_async(a.value().ptr, r.data, r.byte_size).is_ok()) {
                        r.vram = a.value();
                        r.vram_type_id = r.type_id;
                        uploaded_mtp.push_back(&r);
                    } else {
                        cuda_->free_vram(a.value());
                    }
                }
            }
        };
        const char* c057_lm_env = std::getenv("WININFER_GPU_LMHEAD_C057");
        const char* c057_qkv_env = std::getenv("WININFER_GPU_DN_QKV_C057");
        const bool c057_targeted = (c057_lm_env && c057_lm_env[0] == '1') ||
                                   (c057_qkv_env && c057_qkv_env[0] == '1');
        if (!mtp_out_cpu && !can_share_base_lm_head) {
            try_up_mtp(mtp_refs_.output_weight);
        }
        if (!c057_targeted) {
            try_up_mtp(lr.attn_q);
            try_up_mtp(lr.attn_output);
        }
        if (!uploaded_mtp.empty()) {
            Status sync_st = cuda_->synchronize();
            if (!sync_st.is_ok()) {
                for (TensorViewRef* r : uploaded_mtp) {
                    cuda_->free_vram(r->vram);
                    r->vram = cuda::VramAllocation{};
                }
            }
        }

        // Pack lossless Q4_0->Q8_0 split eh_proj (W_e | W_h) + MTP blk.40 HC/KV (and Q/O if room)
        // into one 256B-aligned VRAM slab to eliminate ~1s prefill_mtp_kv_batch CPU eh_proj bottleneck
        // with zero WDDM slab fragmentation.
        const bool eh_gpu_disabled = (std::getenv("WININFER_DISABLE_MTP_EH_GPU") != nullptr &&
                                      std::getenv("WININFER_DISABLE_MTP_EH_GPU")[0] == '1');
        if (!eh_gpu_disabled && mtp_refs_.eh_proj.type_id == 2u && mtp_refs_.eh_proj.data != nullptr &&
            (hs % 32u) == 0u) {
            auto align256 = [](u64 n) -> u64 { return (n + 255ULL) & ~255ULL; };
            const u64 bpr_half = hs / 32u;
            const u64 bpr_full = bpr_half * 2u;
            const u64 half_q8_bytes = static_cast<u64>(hs) * bpr_half * 34ULL;
            std::vector<u8> we_q8(static_cast<size_t>(half_q8_bytes));
            std::vector<u8> wh_q8(static_cast<size_t>(half_q8_bytes));
            const auto* src_blks = reinterpret_cast<const cuda::BlockQ4_0*>(mtp_refs_.eh_proj.data);
            auto* dst_we = reinterpret_cast<cuda::BlockQ8_0*>(we_q8.data());
            auto* dst_wh = reinterpret_cast<cuda::BlockQ8_0*>(wh_q8.data());
            for (u64 r = 0; r < hs; ++r) {
                const auto* row_in = src_blks + r * bpr_full;
                auto* row_we = dst_we + r * bpr_half;
                auto* row_wh = dst_wh + r * bpr_half;
                for (u64 b = 0; b < bpr_half; ++b) {
                    row_we[b].d = row_in[b].d;
                    row_wh[b].d = row_in[b + bpr_half].d;
                    for (u32 j = 0u; j < 16u; ++j) {
                        const u8 qe = row_in[b].qs[j];
                        row_we[b].qs[j] = static_cast<i8>(static_cast<i32>(qe & 0x0Fu) - 8);
                        row_we[b].qs[j + 16u] = static_cast<i8>(static_cast<i32>((qe >> 4) & 0x0Fu) - 8);
                        const u8 qh = row_in[b + bpr_half].qs[j];
                        row_wh[b].qs[j] = static_cast<i8>(static_cast<i32>(qh & 0x0Fu) - 8);
                        row_wh[b].qs[j + 16u] = static_cast<i8>(static_cast<i32>((qh >> 4) & 0x0Fu) - 8);
                    }
                }
            }
            struct MtpSlice {
                TensorViewRef* ref = nullptr;
                cuda::VramAllocation* direct = nullptr;
                const void* src = nullptr;
                u64 bytes = 0;
                u64 offset = 0;
                u32 gpu_type = 0;
            };
            std::vector<MtpSlice> mstaged;
            u64 mcur = 0u;
            const u64 free_m = cuda_->query_free_vram_bytes();
            const u64 budget_m = cuda_->vram_remaining_budget_bytes();
            auto mstage = [&](TensorViewRef* rptr, cuda::VramAllocation* dptr,
                              const void* src, u64 bytes, u32 tid, bool optional) -> bool {
                if (src == nullptr || bytes == 0u) return false;
                if (rptr != nullptr && rptr->vram.ptr != nullptr) return false;
                const u64 next = mcur + align256(bytes);
                if (next > budget_m) return false;
                if (free_m < next + (optional ? (mtp_free_reserve + 32ULL * 1024ULL * 1024ULL) : mtp_free_reserve)) {
                    return false;
                }
                mstaged.push_back(MtpSlice{rptr, dptr, src, bytes, mcur, tid});
                mcur = next;
                return true;
            };
            mstage(nullptr, &mtp_eh_we_vram_, we_q8.data(), half_q8_bytes, 8u, false);
            mstage(nullptr, &mtp_eh_wh_vram_, wh_q8.data(), half_q8_bytes, 8u, false);
            mstage(&lr.hc_attn_down, nullptr, lr.hc_attn_down.data, lr.hc_attn_down.byte_size, lr.hc_attn_down.type_id, false);
            mstage(&lr.hc_attn_up, nullptr, lr.hc_attn_up.data, lr.hc_attn_up.byte_size, lr.hc_attn_up.type_id, false);
            mstage(&lr.attn_k, nullptr, lr.attn_k.data, lr.attn_k.byte_size, lr.attn_k.type_id, false);
            mstage(&lr.attn_v, nullptr, lr.attn_v.data, lr.attn_v.byte_size, lr.attn_v.type_id, false);
            mstage(&lr.attn_q, nullptr, lr.attn_q.data, lr.attn_q.byte_size, lr.attn_q.type_id, true);
            mstage(&lr.attn_output, nullptr, lr.attn_output.data, lr.attn_output.byte_size, lr.attn_output.type_id, true);
            if (mcur > 0u) {
                auto ma = cuda_->allocate_vram(mcur);
                if (ma.is_ok()) {
                    u8* base = static_cast<u8*>(ma.value().ptr);
                    bool ok = true;
                    for (const auto& s : mstaged) {
                        if (!cuda_->copy_h2d_async(base + s.offset, s.src, s.bytes).is_ok()) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok && cuda_->synchronize().is_ok()) {
                        mtp_eh_arena_ = ma.value();
                        for (const auto& s : mstaged) {
                            cuda::VramAllocation slice{base + s.offset, s.bytes};
                            if (s.direct != nullptr) {
                                *s.direct = slice;
                            } else if (s.ref != nullptr) {
                                s.ref->vram = slice;
                                s.ref->vram_type_id = s.gpu_type;
                                s.ref->vram_is_slice = true;
                            }
                        }
                    } else {
                        cuda_->free_vram(ma.value());
                    }
                }
            }
        }
    }

    mtp_loaded_ = true;
    const bool share_dis_log = (std::getenv("WININFER_DISABLE_MTP_SHARE_LMHEAD") != nullptr &&
                                std::getenv("WININFER_DISABLE_MTP_SHARE_LMHEAD")[0] == '1');
    const bool out_cpu_log = (std::getenv("WININFER_MTP_OUT_CPU") != nullptr &&
                              std::getenv("WININFER_MTP_OUT_CPU")[0] == '1');
    const bool using_shared_gpu_lm =
        !share_dis_log && !out_cpu_log &&
        output_weight_ref_.vram.ptr != nullptr &&
        !mtp_refs_.output_weight.vram.ptr &&
        output_weight_ref_.info != nullptr &&
        mtp_refs_.output_weight.info != nullptr &&
        output_weight_ref_.info->dims == mtp_refs_.output_weight.info->dims;
    diag::Logger::instance().log(diag::LogLevel::Info, "MTP",
        "Loaded Qwen4 MTP Q4_0 sidecar (" + mtp_path.filename().string() +
        ", out_vram=" + std::string(using_shared_gpu_lm ? "shared_gpu_q8" : (mtp_refs_.output_weight.vram.ptr ? "gpu" : "cpu")) +
        ", eh_vram=" + std::string(mtp_eh_we_vram_.ptr ? "gpu" : "cpu") +
        ", q_vram=" + std::string(lr.attn_q.vram.ptr ? "gpu" : "cpu") +
        ", free_vram=" + std::to_string(cuda_ ? cuda_->query_free_vram_bytes() / (1024ULL * 1024ULL) : 0ULL) + " MiB)");
    return Status::ok();
}

void Qwen4Engine::allocate_mtp_checkpoints(u32 num_slots) {
    if (num_slots <= allocated_ckpt_slots_) {
        return;
    }
    mtp_dn_ckpts_.resize(num_slots);
    for (u32 s = allocated_ckpt_slots_; s < num_slots; ++s) {
        mtp_dn_ckpts_[s].resize(num_dn_layers_);
        for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
            const u32 dn = layer_to_dn_idx_[l];
            if (dn != UINT32_MAX) {
                mtp_dn_ckpts_[s][dn].conv_buf.resize(deltanet_states_[l].conv_buffer.size());
                mtp_dn_ckpts_[s][dn].state.resize(deltanet_states_[l].recurrent_state.size());
            }
        }
    }
    mtp_ple_conv_ckpts_.resize(num_slots);
    for (u32 s = allocated_ckpt_slots_; s < num_slots; ++s) {
        mtp_ple_conv_ckpts_[s].resize(ple_conv_buf_.size());
    }
    mtp_ple_pos_ckpts_.resize(num_slots, 0);
    allocated_ckpt_slots_ = num_slots;
}

void Qwen4Engine::capture_mtp_deltanet_ckpt(u32 slot, u32 dn_idx, const recurrent::DeltaNetLayerState& st) {
    auto& ck = mtp_dn_ckpts_[slot][dn_idx];
    std::memcpy(ck.conv_buf.data(), st.conv_buffer.data(), st.conv_buffer.size() * sizeof(f32));
    std::memcpy(ck.state.data(), st.recurrent_state.data(), st.recurrent_state.size() * sizeof(f32));
    ck.conv_pos = st.conv_pos;
    ck.step_count = st.step_count;
}

void Qwen4Engine::capture_mtp_ple_ckpt(u32 slot) {
    std::memcpy(mtp_ple_conv_ckpts_[slot].data(), ple_conv_buf_.data(), ple_conv_buf_.size() * sizeof(f32));
    mtp_ple_pos_ckpts_[slot] = ple_conv_pos_;
}

void Qwen4Engine::restore_mtp_checkpoint(u32 slot, u32 rollback_seq_len, u64 rollback_hist_len) {
    static const bool gpu_dn_decode_disabled = []() {
        const char* v = std::getenv("WININFER_DISABLE_GPU_DN_DECODE_C068");
        return v != nullptr && v[0] == '1';
    }();
    const bool skip_cpu_dn_copy = (gpu_dn_ && gpu_dn_->is_ready() && gpu_dn_states_synced_ && !gpu_dn_decode_disabled);
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        const u32 dn = layer_to_dn_idx_[l];
        if (dn != UINT32_MAX) {
            if (!skip_cpu_dn_copy) {
                const auto& ck = mtp_dn_ckpts_[slot][dn];
                std::memcpy(deltanet_states_[l].conv_buffer.data(), ck.conv_buf.data(), ck.conv_buf.size() * sizeof(f32));
                std::memcpy(deltanet_states_[l].recurrent_state.data(), ck.state.data(), ck.state.size() * sizeof(f32));
                deltanet_states_[l].conv_pos = ck.conv_pos;
                deltanet_states_[l].step_count = ck.step_count;
            }
        } else {
            kv_states_[l].truncate(rollback_seq_len);
        }
    }
    if (kv_hierarchy_.is_initialized()) {
        (void)kv_hierarchy_.truncate(rollback_seq_len);
    }
    std::memcpy(ple_conv_buf_.data(), mtp_ple_conv_ckpts_[slot].data(), ple_conv_buf_.size() * sizeof(f32));
    ple_conv_pos_ = mtp_ple_pos_ckpts_[slot];
    if (token_history_.size() > rollback_hist_len) {
        token_history_.resize(rollback_hist_len);
    }
}

Status Qwen4Engine::step_mtp_draft(
    u32 tok_id,
    u32 pos,
    const f32* h_state_hc,
    f32* out_h_nextn,
    f32* out_logits,
    bool compute_logits) {

    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;

    // 1. Token embedding lookup (use base Q8_0 embedding for exact representation parity)
    const u8* row_ptr = token_embd_ref_.data + static_cast<u64>(tok_id) * token_embd_row_bytes_;
    Status st = dequantize_row_to_f32(token_embd_ref_.info->type, row_ptr, tok_emb_buf_.data(), hs);
    if (!st.is_ok()) return st;

    // 2. enorm(e) + hnorm(h) -> factored lossless W_e*e + W_h*h on GPU (or batched CPU fallback)
    const bool kv_only_early = (out_h_nextn == nullptr && (!compute_logits || out_logits == nullptr));
    static thread_local f64 g_d_eh = 0, g_d_hca = 0, g_d_qkv = 0, g_d_ac = 0, g_d_ao = 0, g_d_hcf = 0, g_d_moe = 0, g_d_hd = 0, g_d_lm = 0;
    static thread_local u64 g_d_n = 0;
    const bool prof_d = cfg_.enable_profile && profiling_decode_phase_ && !kv_only_early;
    const auto td_eh0 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    cpu::rmsnorm_avx2(tok_emb_buf_.data(), mtp_refs_.enorm, mtp_enorm_buf_.data(), hs, qwen_cfg_.rms_norm_eps);
    if (mtp_eh_we_vram_.ptr != nullptr && mtp_eh_wh_vram_.ptr != nullptr && cuda_ && cuda_->is_available()) {
        // Compute hnorm(h) x hc and run fused W_e*e + W_h*h + broadcast_add in ONE GPU round-trip.
        for (u32 c = 0; c < hc; ++c) {
            cpu::rmsnorm_avx2(
                h_state_hc + static_cast<size_t>(c) * hs,
                mtp_refs_.hnorm + static_cast<size_t>(c) * hs,
                mtp_eh_batch_buf_.data() + static_cast<size_t>(c) * hs,
                hs,
                qwen_cfg_.rms_norm_eps);
        }
        st = cuda_->gemm_eh_pair_sync(
            mtp_eh_we_vram_, mtp_eh_wh_vram_, 8u,
            mtp_enorm_buf_.data(), mtp_eh_batch_buf_.data(), mtp_streams_.data(),
            1u, hc, hs);
        if (!st.is_ok()) return st;
        gpu_ops_ += 1u + hc;
    } else {
        for (u32 c = 0; c < hc; ++c) {
            f32* row = mtp_eh_batch_buf_.data() + static_cast<size_t>(c) * 2u * hs;
            std::memcpy(row, mtp_enorm_buf_.data(), hs * sizeof(f32));
            cpu::rmsnorm_avx2(
                h_state_hc + static_cast<size_t>(c) * hs,
                mtp_refs_.hnorm + static_cast<size_t>(c) * hs,
                row + hs,
                hs,
                qwen_cfg_.rms_norm_eps);
        }
        st = gemm_tensor_ref(mtp_refs_.eh_proj, mtp_eh_batch_buf_.data(), mtp_streams_.data(), hc, hs, 2u * hs);
        if (!st.is_ok()) return st;
    }
    const auto td_hca0 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_d) g_d_eh += elapsed_ms(td_eh0);

    // 3. Full-attention QSA layer (blk.40)
    const LayerTensorRefs& lr = mtp_refs_.layer;
    st = run_hyper_conn_mix_ref(
        lr.hc_attn_norm, lr.hc_attn_down, lr.hc_attn_up, true,
        mtp_streams_, layer_in_, inject_w_buf_);
    if (!st.is_ok()) return st;
    if (prof_d) g_d_hca += elapsed_ms(td_hca0);

    const u32 n_heads = qwen_cfg_.num_attention_heads;
    const u32 n_kv = qwen_cfg_.num_key_value_heads;
    const u32 hdim = qwen_cfg_.head_dim;
    const u32 q_dim = n_heads * hdim;
    const u32 kv_dim = n_kv * hdim;

    const bool kv_only = kv_only_early;
    if (kv_only) {
        // Prefill / all-drafts-accepted catch-up only needs blk.40's K/V/indexer-K cache.
        if (!(st = gemv_tensor_ref(lr.attn_k, layer_in_.data(), k_buf_.data(), kv_dim, hs)).is_ok()) return st;
        if (!(st = gemv_tensor_ref(lr.attn_v, layer_in_.data(), v_buf_.data(), kv_dim, hs)).is_ok()) return st;
        if (!(st = gemv_tensor_ref(lr.indexer_k, layer_in_.data(), idx_k_buf_.data(), idx_k_buf_.size(), hs)).is_ok()) return st;
        for (u32 h = 0; h < n_kv; ++h) {
            f32* k_h = k_buf_.data() + static_cast<u64>(h) * hdim;
            cpu::rmsnorm_avx2(k_h, lr.attn_k_norm, k_h, hdim, qwen_cfg_.rms_norm_eps);
        }
        const u32 rdim = qwen_cfg_.rot_dim();
        if (rdim > 0) {
            cpu::rope_partial_f32(k_buf_.data(), n_kv, hdim, rdim, pos,
                                  qwen_cfg_.rope_theta, qwen_cfg_.mrope_interleaved);
        }
        return mtp_kv_state_.append(k_buf_.data(), v_buf_.data(), idx_k_buf_.data());
    }

    const bool need_mtp_idx_q = (qwen_cfg_.indexer_budget == 0u || pos + 1u > qwen_cfg_.indexer_budget);
    const auto td_qkv0 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (lr.attn_q.vram.ptr != nullptr && cuda_ && cuda_->is_available()) {
        // Overlap CPU K/V/indexer projections behind GPU attn_q (eliminates 2 WDDM sync round-trips).
        gpu_ops_ += 1;
        if (!(st = cuda_->gemv_resident_async(lr.attn_q.vram, lr.attn_q.gpu_type_id(), layer_in_.data(), q_dim * 2, hs)).is_ok()) return st;
        cpu_ops_ += need_mtp_idx_q ? 4 : 3;
        if (!(st = cpu::gemv_quant_avx2(*pool_, lr.attn_k.type_id, lr.attn_k.data, layer_in_.data(), k_buf_.data(), kv_dim, hs)).is_ok()) return st;
        if (!(st = cpu::gemv_quant_avx2(*pool_, lr.attn_v.type_id, lr.attn_v.data, layer_in_.data(), v_buf_.data(), kv_dim, hs)).is_ok()) return st;
        if (need_mtp_idx_q) {
            if (!(st = cpu::gemv_quant_avx2(*pool_, lr.indexer_q.type_id, lr.indexer_q.data, layer_in_.data(), idx_q_buf_.data(), idx_q_buf_.size(), hs)).is_ok()) return st;
        }
        if (!(st = cpu::gemv_quant_avx2(*pool_, lr.indexer_k.type_id, lr.indexer_k.data, layer_in_.data(), idx_k_buf_.data(), idx_k_buf_.size(), hs)).is_ok()) return st;
        if (!(st = cuda_->gemv_resident_finish(q_and_gate_buf_.data(), q_dim * 2)).is_ok()) return st;
    } else {
        if (!(st = gemv_tensor_ref(lr.attn_q, layer_in_.data(), q_and_gate_buf_.data(), q_dim * 2, hs)).is_ok()) return st;
        if (!(st = gemv_tensor_ref(lr.attn_k, layer_in_.data(), k_buf_.data(), kv_dim, hs)).is_ok()) return st;
        if (!(st = gemv_tensor_ref(lr.attn_v, layer_in_.data(), v_buf_.data(), kv_dim, hs)).is_ok()) return st;
        if (need_mtp_idx_q) {
            if (!(st = gemv_tensor_ref(lr.indexer_q, layer_in_.data(), idx_q_buf_.data(), idx_q_buf_.size(), hs)).is_ok()) return st;
        }
        if (!(st = gemv_tensor_ref(lr.indexer_k, layer_in_.data(), idx_k_buf_.data(), idx_k_buf_.size(), hs)).is_ok()) return st;
    }
    const auto td_qkv1 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_d) g_d_qkv += elapsed_ms(td_qkv0);

    attention::QwenSparseAttnParams ap;
    ap.num_heads = n_heads;
    ap.num_kv_heads = n_kv;
    ap.head_dim = hdim;
    ap.rot_dim = qwen_cfg_.rot_dim();
    ap.rope_theta = qwen_cfg_.rope_theta;
    ap.rope_interleaved = qwen_cfg_.mrope_interleaved;
    ap.rms_norm_eps = qwen_cfg_.rms_norm_eps;
    ap.indexer_n_heads = qwen_cfg_.indexer_n_heads;
    ap.indexer_kv_heads = qwen_cfg_.indexer_kv_heads;
    ap.indexer_head_dim = qwen_cfg_.indexer_head_dim;
    ap.indexer_budget = qwen_cfg_.indexer_budget;
    ap.apply_qk_norm = true;
    ap.q_norm_weight = lr.attn_q_norm;
    ap.k_norm_weight = lr.attn_k_norm;

    st = attention::qwen_sparse_attention_batch(
        *pool_, mtp_kv_state_, ap, pos, 1u,
        q_and_gate_buf_.data(), k_buf_.data(), v_buf_.data(),
        need_mtp_idx_q ? idx_q_buf_.data() : nullptr,
        idx_k_buf_.data(), attn_val_buf_.data(),
        &cfg_.indexer_config, cuda_.get());
    if (!st.is_ok()) return st;
    const auto td_ac1 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_d) g_d_ac += elapsed_ms(td_qkv1);

    st = gemv_tensor_ref(lr.attn_output, attn_val_buf_.data(), attn_out_.data(), hs, q_dim);
    if (!st.is_ok()) return st;
    run_hyper_conn_combine(attn_out_, inject_w_buf_, mtp_streams_);
    const auto td_ao1 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_d) g_d_ao += elapsed_ms(td_ac1);

    // 4. MoE FFN layer (blk.40)
    st = run_hyper_conn_mix_ref(
        lr.hc_ffn_norm, lr.hc_ffn_down, lr.hc_ffn_up, true,
        mtp_streams_, layer_in_, inject_w_buf_);
    if (!st.is_ok()) return st;
    const auto td_hcf1 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_d) g_d_hcf += elapsed_ms(td_ao1);

    moe_ws_.profile_timing = false;
    st = moe::run_moe_layer(*pool_, lr.moe, layer_in_.data(), moe_out_.data(), moe_ws_);
    if (!st.is_ok()) return st;
    cpu_ops_ += 26;
    run_hyper_conn_combine(moe_out_, inject_w_buf_, mtp_streams_);
    const auto td_moe1 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (prof_d) g_d_moe += elapsed_ms(td_hcf1);

    if (out_h_nextn != nullptr) {
        std::memcpy(out_h_nextn, mtp_streams_.data(), hc_dim * sizeof(f32));
    }

    if (compute_logits && out_logits != nullptr) {
        st = run_hyper_conn_mix_ref(
            mtp_refs_.hc_head_norm, mtp_refs_.hc_head_down, mtp_refs_.hc_head_up, false,
            mtp_streams_, layer_in_, inject_w_buf_);
        if (!st.is_ok()) return st;
        const auto td_hd1 = prof_d ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof_d) g_d_hd += elapsed_ms(td_moe1);
        // Reuse resident base Q8_0 output.weight on GPU when shapes match (0 extra VRAM,
        // exact LM head match with trunk verify -> higher acceptance + ~3x faster drafting).
        static const bool mtp_share_disabled = []() {
            const char* v = std::getenv("WININFER_DISABLE_MTP_SHARE_LMHEAD");
            return v != nullptr && v[0] == '1';
        }();
        static const bool mtp_out_cpu = []() {
            const char* v = std::getenv("WININFER_MTP_OUT_CPU");
            return v != nullptr && v[0] == '1';
        }();
        const bool use_shared_lm =
            !mtp_share_disabled && !mtp_out_cpu &&
            output_weight_ref_.vram.ptr != nullptr &&
            !mtp_refs_.output_weight.vram.ptr &&
            output_weight_ref_.info != nullptr &&
            mtp_refs_.output_weight.info != nullptr &&
            output_weight_ref_.info->dims == mtp_refs_.output_weight.info->dims;
        st = gemv_tensor_ref(
            use_shared_lm ? output_weight_ref_ : mtp_refs_.output_weight,
            layer_in_.data(), out_logits, qwen_cfg_.vocab_size, hs);
        if (!st.is_ok()) return st;
        if (prof_d) {
            g_d_lm += elapsed_ms(td_hd1);
            ++g_d_n;
            if (g_d_n % 40u == 0u) {
                const f64 inv = 1.0 / static_cast<f64>(g_d_n);
                diag::Logger::instance().log(diag::LogLevel::Info, "MTP_PROF",
                    "draft_avg(n=" + std::to_string(g_d_n) +
                    "): eh=" + std::to_string(g_d_eh * inv) +
                    " hca=" + std::to_string(g_d_hca * inv) +
                    " qkv=" + std::to_string(g_d_qkv * inv) +
                    " ac=" + std::to_string(g_d_ac * inv) +
                    " ao=" + std::to_string(g_d_ao * inv) +
                    " hcf=" + std::to_string(g_d_hcf * inv) +
                    " moe=" + std::to_string(g_d_moe * inv) +
                    " hd=" + std::to_string(g_d_hd * inv) +
                    " lm=" + std::to_string(g_d_lm * inv) + " ms");
            }
        }
    }
    return Status::ok();
}

Status Qwen4Engine::prefill_mtp_kv_batch(
    const u32* token_ids,
    const f32* h_states_hc,
    u32 batch_m,
    u32 start_pos) {
    if (batch_m == 0u) return Status::ok();
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 lr_dim = qwen_cfg_.hc_lowrank;
    const u32 down_rows = lr_dim + hc;
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    const u32 n_kv = qwen_cfg_.num_key_value_heads;
    const u32 hdim = qwen_cfg_.head_dim;
    const u32 kv_dim = n_kv * hdim;
    const u32 idx_k_dim = qwen_cfg_.indexer_kv_heads * qwen_cfg_.indexer_head_dim;
    const u32 rdim = qwen_cfg_.rot_dim();
    const LayerTensorRefs& lr = mtp_refs_.layer;

    // Process in sub-batches of <= 64 tokens so [sub * hc, 2*hs] stays <= 4 MiB while
    // eliminating ~98% of redundant eh_proj/hc/k/v/indexer_k weight reads vs 1-token loop.
    constexpr u32 kSubMax = 64u;
    const u32 alloc_sub = (std::min<u32>)(batch_m, kSubMax);
    ensure_batch_buffers(alloc_sub);
    const bool use_eh_gpu = (mtp_eh_we_vram_.ptr != nullptr && mtp_eh_wh_vram_.ptr != nullptr &&
                             cuda_ && cuda_->is_available());
    std::vector<f32> eh_batch;
    std::vector<f32> e_norm_batch;
    std::vector<f32> e_out_batch;
    std::vector<f32> e_norm_tmp;
    if (use_eh_gpu) {
        e_norm_batch.resize(static_cast<size_t>(alloc_sub) * hs);
        e_out_batch.resize(static_cast<size_t>(alloc_sub) * hs);
    } else {
        eh_batch.resize(static_cast<size_t>(alloc_sub) * hc * 2u * hs);
        e_norm_tmp.resize(hs);
    }
    const bool prof_mtp = cfg_.enable_profile || cfg_.prefill_stats;
    f64 t_emb_ms = 0.0, t_eh_ms = 0.0, t_hc_ms = 0.0, t_kv_gemm_ms = 0.0, t_kv_app_ms = 0.0;

    for (u32 off = 0u; off < batch_m; off += kSubMax) {
        const u32 sub = (std::min<u32>)(kSubMax, batch_m - off);
        const auto t0 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        Status st = Status::ok();
        if (use_eh_gpu) {
            std::atomic<bool> emb_ok{true};
            pool_->parallel_for(0, sub, [&](u64 m_idx) {
                const u32 m = static_cast<u32>(m_idx);
                const u32 tok_id = token_ids[off + m];
                const u8* row_ptr = token_embd_ref_.data + static_cast<u64>(tok_id) * token_embd_row_bytes_;
                f32* en_dst = e_norm_batch.data() + static_cast<size_t>(m) * hs;
                f32* en_tmp = e_out_batch.data() + static_cast<size_t>(m) * hs;
                if (!dequantize_row_to_f32(token_embd_ref_.info->type, row_ptr, en_tmp, hs).is_ok()) {
                    emb_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                cpu::rmsnorm_avx2(en_tmp, mtp_refs_.enorm, en_dst, hs, qwen_cfg_.rms_norm_eps);
                const f32* h_m = h_states_hc + static_cast<size_t>(off + m) * hc_dim;
                f32* hn_dst = hc_xn_batch_.data() + static_cast<size_t>(m) * hc_dim;
                for (u32 c = 0u; c < hc; ++c) {
                    cpu::rmsnorm_avx2(h_m + static_cast<size_t>(c) * hs,
                                      mtp_refs_.hnorm + static_cast<size_t>(c) * hs,
                                      hn_dst + static_cast<size_t>(c) * hs, hs, qwen_cfg_.rms_norm_eps);
                }
            });
            if (!emb_ok.load(std::memory_order_relaxed)) {
                return Status::error(StatusCode::InvalidArgument, "MTP prefill embedding dequant failed");
            }
            const auto t1 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (prof_mtp) t_emb_ms += elapsed_ms(t0);
            if (!(st = cuda_->gemm_eh_pair_sync(
                    mtp_eh_we_vram_, mtp_eh_wh_vram_, 8u,
                    e_norm_batch.data(), hc_xn_batch_.data(), streams_batch_.data(),
                    sub, hc, hs)).is_ok()) {
                return st;
            }
            gpu_ops_ += static_cast<u64>(sub) * (1u + hc);
            const auto t2 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (prof_mtp) t_eh_ms += elapsed_ms(t1);
        } else {
            for (u32 m = 0u; m < sub; ++m) {
                const u32 tok_id = token_ids[off + m];
                const u8* row_ptr = token_embd_ref_.data + static_cast<u64>(tok_id) * token_embd_row_bytes_;
                st = dequantize_row_to_f32(token_embd_ref_.info->type, row_ptr, tok_emb_buf_.data(), hs);
                if (!st.is_ok()) return st;
                cpu::rmsnorm_avx2(tok_emb_buf_.data(), mtp_refs_.enorm, e_norm_tmp.data(), hs, qwen_cfg_.rms_norm_eps);
                const f32* h_m = h_states_hc + static_cast<size_t>(off + m) * hc_dim;
                for (u32 c = 0u; c < hc; ++c) {
                    f32* dst = eh_batch.data() + static_cast<size_t>(m * hc + c) * 2u * hs;
                    std::memcpy(dst, e_norm_tmp.data(), hs * sizeof(f32));
                    cpu::rmsnorm_avx2(h_m + static_cast<size_t>(c) * hs,
                                      mtp_refs_.hnorm + static_cast<size_t>(c) * hs,
                                      dst + hs, hs, qwen_cfg_.rms_norm_eps);
                }
            }
            const auto t1 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (prof_mtp) t_emb_ms += elapsed_ms(t0);
            st = gemm_tensor_ref(mtp_refs_.eh_proj, eh_batch.data(), streams_batch_.data(),
                                 static_cast<u64>(sub) * hc, hs, 2u * hs);
            if (!st.is_ok()) return st;
            const auto t2 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (prof_mtp) t_eh_ms += elapsed_ms(t1);
        }

        // Batched HC_attn mix for blk.40 (fused GPU when resident)
        const auto t_hc0 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        pool_->parallel_for(0, sub, [&](u64 m_idx) {
            const u32 m = static_cast<u32>(m_idx);
            const f32* sm = streams_batch_.data() + static_cast<size_t>(m) * hc_dim;
            f32* xm = hc_xn_batch_.data() + static_cast<size_t>(m) * hc_dim;
            for (u32 c = 0u; c < hc; ++c) {
                cpu::rmsnorm_avx2(sm + static_cast<size_t>(c) * hs, lr.hc_attn_norm + static_cast<size_t>(c) * hs,
                                  xm + static_cast<size_t>(c) * hs, hs, qwen_cfg_.rms_norm_eps);
            }
        });
        if (lr.hc_attn_down.vram.ptr != nullptr && lr.hc_attn_up.vram.ptr != nullptr &&
            cuda_ && cuda_->is_available()) {
            if (!(st = cuda_->hc_mix_fused_batch_sync(
                    lr.hc_attn_down.vram, lr.hc_attn_down.gpu_type_id(),
                    lr.hc_attn_up.vram, lr.hc_attn_up.gpu_type_id(),
                    true, hc_xn_batch_.data(), layer_in_batch_.data(), inject_w_batch_.data(),
                    sub, hc, hs, lr_dim)).is_ok()) return st;
            gpu_ops_ += 2u * sub;
        } else {
            if (!(st = gemm_tensor_ref(lr.hc_attn_down, hc_xn_batch_.data(), hc_down_batch_.data(),
                                       sub, down_rows, hc_dim)).is_ok()) return st;
            for (u32 m = 0u; m < sub; ++m) {
                f32* dm = hc_down_batch_.data() + static_cast<size_t>(m) * down_rows;
                for (u32 i = 0u; i < lr_dim; ++i) dm[i] *= inv_hc;
                cpu::fast_silu_inplace_avx2(dm, lr_dim);
            }
            if (!(st = gemm_tensor_ref(lr.hc_attn_up, hc_down_batch_.data(), hc_gate_batch_.data(),
                                       sub, hc_dim, lr_dim)).is_ok()) return st;
            pool_->parallel_for(0, sub, [&](u64 m_idx) {
                const u32 m = static_cast<u32>(m_idx);
                const f32* xm = hc_xn_batch_.data() + static_cast<size_t>(m) * hc_dim;
                const f32* gm = hc_gate_batch_.data() + static_cast<size_t>(m) * hc_dim;
                f32* om = layer_in_batch_.data() + static_cast<size_t>(m) * hs;
                std::memset(om, 0, hs * sizeof(f32));
                for (u32 c = 0u; c < hc; ++c) {
                    const f32* xc = xm + static_cast<size_t>(c) * hs;
                    const f32* gc = gm + static_cast<size_t>(c) * hs;
                    for (u32 i = 0u; i < hs; ++i) {
                        const f32 gate = 2.0f / (1.0f + std::exp(-gc[i] * inv_hc));
                        om[i] += gate * xc[i];
                    }
                }
                for (u32 i = 0u; i < hs; ++i) om[i] *= inv_hc;
            });
        }
        const auto t3 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof_mtp) t_hc_ms += elapsed_ms(t_hc0);

        // Batched K, V, and Indexer-K projections -> sequential KV cache append
        if (!(st = gemm_tensor_ref(lr.attn_k, layer_in_batch_.data(), k_batch_.data(), sub, kv_dim, hs)).is_ok()) return st;
        if (!(st = gemm_tensor_ref(lr.attn_v, layer_in_batch_.data(), v_batch_.data(), sub, kv_dim, hs)).is_ok()) return st;
        if (!(st = gemm_tensor_ref(lr.indexer_k, layer_in_batch_.data(), idx_k_batch_.data(), sub, idx_k_dim, hs)).is_ok()) return st;
        const auto t4 = prof_mtp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof_mtp) t_kv_gemm_ms += elapsed_ms(t3);
        for (u32 m = 0u; m < sub; ++m) {
            f32* km = k_batch_.data() + static_cast<size_t>(m) * kv_dim;
            for (u32 h = 0u; h < n_kv; ++h) {
                f32* k_h = km + static_cast<u64>(h) * hdim;
                cpu::rmsnorm_avx2(k_h, lr.attn_k_norm, k_h, hdim, qwen_cfg_.rms_norm_eps);
            }
            if (rdim > 0u) {
                cpu::rope_partial_f32(km, n_kv, hdim, rdim, start_pos + off + m,
                                      qwen_cfg_.rope_theta, qwen_cfg_.mrope_interleaved);
            }
            if (!(st = mtp_kv_state_.append(
                    km,
                    v_batch_.data() + static_cast<size_t>(m) * kv_dim,
                    idx_k_batch_.data() + static_cast<size_t>(m) * idx_k_dim)).is_ok()) {
                return st;
            }
        }
        if (prof_mtp) t_kv_app_ms += elapsed_ms(t4);
    }
    if (prof_mtp) {
        diag::Logger::instance().log(diag::LogLevel::Info, "MTP",
            "prefill_mtp_kv_batch detail: emb=" + std::to_string(t_emb_ms) +
            "ms eh=" + std::to_string(t_eh_ms) +
            "ms hc=" + std::to_string(t_hc_ms) +
            "ms kv_gemm=" + std::to_string(t_kv_gemm_ms) +
            "ms kv_app=" + std::to_string(t_kv_app_ms) + "ms");
    }
    return Status::ok();
}

void Qwen4Engine::ensure_batch_buffers(u32 batch_m) {
    if (batch_m <= allocated_batch_m_) {
        return;
    }
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 lr = qwen_cfg_.hc_lowrank;
    const u32 q_dim = qwen_cfg_.num_attention_heads * qwen_cfg_.head_dim;
    const u32 kv_dim = qwen_cfg_.num_key_value_heads * qwen_cfg_.head_dim;
    const u32 idx_q_dim = qwen_cfg_.indexer_n_heads * qwen_cfg_.indexer_head_dim;
    const u32 idx_k_dim = qwen_cfg_.indexer_kv_heads * qwen_cfg_.indexer_head_dim;
    const u32 dn_key_dim = qwen_cfg_.linear_num_key_heads * qwen_cfg_.linear_key_head_dim;
    const u32 dn_val_dim = qwen_cfg_.linear_num_value_heads * qwen_cfg_.linear_value_head_dim;
    const u32 dn_conv_dim = 2u * dn_key_dim + dn_val_dim;

    streams_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);
    layer_in_batch_.resize(static_cast<size_t>(batch_m) * hs);
    attn_out_batch_.resize(static_cast<size_t>(batch_m) * hs);
    moe_out_batch_.resize(static_cast<size_t>(batch_m) * hs);
    inject_w_batch_.resize(static_cast<size_t>(batch_m) * hc);
    hc_xn_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);
    hc_down_batch_.resize(static_cast<size_t>(batch_m) * (lr + hc));
    hc_gate_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);
    q_and_gate_batch_.resize(static_cast<size_t>(batch_m) * q_dim * 2u);
    k_batch_.resize(static_cast<size_t>(batch_m) * kv_dim);
    v_batch_.resize(static_cast<size_t>(batch_m) * kv_dim);
    idx_q_batch_.resize(static_cast<size_t>(batch_m) * idx_q_dim);
    idx_k_batch_.resize(static_cast<size_t>(batch_m) * idx_k_dim);
    attn_val_batch_.resize(static_cast<size_t>(batch_m) * q_dim);
    qkv_gate_batch_.resize(static_cast<size_t>(batch_m) * (dn_conv_dim + dn_val_dim));
    beta_alpha_batch_.resize(static_cast<size_t>(batch_m) * qwen_cfg_.linear_num_value_heads * 2u);
    ssm_val_batch_.resize(static_cast<size_t>(batch_m) * dn_val_dim);

    const u32 n_gram = qwen_cfg_.ngram_size;
    const u32 per_gram = qwen_cfg_.heads_per_ngram;
    const u32 n_heads_ple = (n_gram > 1) ? (n_gram - 1) * per_gram : 0;
    const u32 ple_hdim = qwen_cfg_.ple_embed_dim;
    const u64 ple_row_bytes = (ple_hdim > 0)
        ? cpu::ggml_row_bytes(ple_type_id_, ple_hdim)
        : 0;
    ple_offsets_batch_.resize(static_cast<size_t>(batch_m) * n_heads_ple);
    ple_raw_rows_batch_.resize(static_cast<size_t>(batch_m) * n_heads_ple * ple_row_bytes);
    ple_emb_batch_.resize(static_cast<size_t>(batch_m) * n_heads_ple * ple_hdim);
    ple_key_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);
    ple_value_batch_.resize(static_cast<size_t>(batch_m) * hs);
    ple_key_norm_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);
    ple_qry_norm_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);
    ple_gated_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);
    ple_norm_conv_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);
    ple_conv_out_batch_.resize(static_cast<size_t>(batch_m) * hc_dim);

    allocated_batch_m_ = batch_m;
}

Status Qwen4Engine::run_hyper_conn_mix_ref(
    const f32* norm_w,
    const TensorViewRef& down_ref,
    const TensorViewRef& up_ref,
    bool has_inject,
    const std::vector<f32>& streams_in,
    std::vector<f32>& layer_in,
    std::vector<f32>& inject_out) {

    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 lr = qwen_cfg_.hc_lowrank;

    if (norm_w == nullptr) {
        return Status::error(StatusCode::InvalidArgument, "Null HC norm pointer");
    }

    // 1. Grouped RMSNorm per stream [hc, hs]
    for (u32 c = 0; c < hc; ++c) {
        cpu::rmsnorm_avx2(
            streams_in.data() + static_cast<size_t>(c) * hs,
            norm_w + static_cast<size_t>(c) * hs,
            hc_xn_buf_.data() + static_cast<size_t>(c) * hs,
            hs,
            qwen_cfg_.rms_norm_eps);
    }

    // 2. Fast fused GPU Hyper-Connection mix when both down and up weights are VRAM-resident
    if (down_ref.vram.ptr != nullptr && up_ref.vram.ptr != nullptr && cuda_ && cuda_->is_available()) {
        gpu_ops_ += 2;
        return cuda_->hc_mix_fused_sync(
            down_ref.vram, down_ref.gpu_type_id(),
            up_ref.vram, up_ref.gpu_type_id(),
            has_inject,
            hc_xn_buf_.data(),
            layer_in.data(),
            has_inject ? inject_out.data() : nullptr,
            hc, hs, lr);
    }

    // 2b. CPU path: down_inject: [hc_dim, lr (+ hc)] -> out_dim = lr + (has_inject ? hc : 0)
    const u32 down_rows = has_inject ? (lr + hc) : lr;
    Status st = gemv_tensor_ref(down_ref, hc_xn_buf_.data(), hc_down_buf_.data(), down_rows, hc_dim);
    if (!st.is_ok()) return st;

    if (has_inject) {
        for (u32 c = 0; c < hc; ++c) {
            inject_out[c] = hc_down_buf_[lr + c];
        }
    }

    // 3. lo = silu(lo * (1 / hc)), gate = W_up * lo
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    for (u32 i = 0; i < lr; ++i) {
        hc_down_buf_[i] *= inv_hc;
    }
    cpu::fast_silu_inplace_avx2(hc_down_buf_.data(), lr);

    st = gemv_tensor_ref(up_ref, hc_down_buf_.data(), hc_gate_buf_.data(), hc_dim, lr);
    if (!st.is_ok()) return st;

    // 4. mixed = (1 / hc) * sum_{c=0..hc-1} (xn[c] * sigmoid(gate[c]))
    std::fill(layer_in.begin(), layer_in.end(), 0.0f);
    for (u32 c = 0; c < hc; ++c) {
        avx2_accumulate_gated_stream(
            hc_xn_buf_.data() + static_cast<size_t>(c) * hs,
            hc_gate_buf_.data() + static_cast<size_t>(c) * hs,
            layer_in.data(),
            hs,
            inv_hc);
    }
    return Status::ok();
}

void Qwen4Engine::run_hyper_conn_combine(
    const std::vector<f32>& block_out,
    const std::vector<f32>& inject,
    std::vector<f32>& streams_inout) {

    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);
    for (u32 c = 0; c < hc; ++c) {
        const f32 w = 2.0f / (1.0f + std::exp(-inject[c] * inv_hc));
        f32* dst = streams_inout.data() + static_cast<size_t>(c) * hs;
        avx2_fmadd_scaled(block_out.data(), dst, hs, w);
    }
}

Status Qwen4Engine::run_ple_layer(u32 layer_idx, std::vector<f32>& streams_inout) {
    if (!ple_pager_ || !ple_pager_->is_open() || !layer_refs_[layer_idx].has_ple) {
        return Status::ok();
    }
    const LayerTensorRefs& lr = layer_refs_[layer_idx];
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 n_gram = qwen_cfg_.ngram_size;
    const u32 per_gram = qwen_cfg_.heads_per_ngram;
    const u32 n_heads = (n_gram > 1) ? (n_gram - 1) * per_gram : 0;
    const u32 hdim = qwen_cfg_.ple_embed_dim;
    if (n_heads == 0 || qwen_cfg_.ple_layer_multipliers.size() < n_gram ||
        qwen_cfg_.ple_head_offsets.size() < n_heads ||
        qwen_cfg_.ple_head_vocab_sizes.size() < n_heads) {
        return Status::ok();
    }

    // 1. N-gram hash lookup with EOS reset (batched AsyncIo read)
    const u32 eos = qwen_cfg_.ple_eos_token_id;
    std::fill(ple_ctx_buf_.begin(), ple_ctx_buf_.end(), eos);
    ple_ctx_buf_[0] = token_history_.back();
    bool cut = false;
    for (u32 s = 1; s < n_gram; ++s) {
        u32 t = eos;
        if (!cut && token_history_.size() > s) {
            t = token_history_[token_history_.size() - 1 - s];
            if (t == eos) cut = true;
        } else {
            cut = true;
        }
        ple_ctx_buf_[s] = cut ? eos : t;
    }

    const u64 row_bytes = cpu::ggml_row_bytes(ple_type_id_, hdim);
    for (u32 n = 2; n <= n_gram; ++n) {
        u64 mixed = static_cast<u64>(ple_ctx_buf_[0]) * qwen_cfg_.ple_layer_multipliers[0];
        for (u32 j = 1; j < n; ++j) {
            mixed ^= static_cast<u64>(ple_ctx_buf_[j]) * qwen_cfg_.ple_layer_multipliers[j];
        }
        const u32 base = (n - 2) * per_gram;
        for (u32 g = 0; g < per_gram; ++g) {
            const u32 hi = base + g;
            const u64 row_idx = (mixed % qwen_cfg_.ple_head_vocab_sizes[hi]) + qwen_cfg_.ple_head_offsets[hi];
            ple_offsets_buf_[hi] = row_idx * row_bytes;
        }
    }

    const auto t_io0 = std::chrono::steady_clock::now();
    Status rst = ple_pager_->read_rows_batch(
        ple_offsets_buf_.data(), n_heads, row_bytes, ple_raw_rows_buf_.data());
    if (cfg_.enable_profile && profiling_decode_phase_) {
        active_profile_.ple_io_ms += elapsed_ms(t_io0);
    }
    if (!rst.is_ok()) return rst;

    const auto t_ple_cmp0 = std::chrono::steady_clock::now();
    for (u32 hi = 0; hi < n_heads; ++hi) {
        Status dst = dequantize_row_to_f32(
            static_cast<GGMLType>(ple_type_id_),
            ple_raw_rows_buf_.data() + static_cast<size_t>(hi) * row_bytes,
            ple_emb_buf_.data() + static_cast<size_t>(hi) * hdim,
            hdim);
        if (!dst.is_ok()) return dst;
    }

    // 2. Project key [hc_dim] and value [hs]
    Status st = gemv_tensor_ref(lr.ple_key, ple_emb_buf_.data(), ple_key_buf_.data(), hc_dim, n_heads * hdim);
    if (!st.is_ok()) return st;
    st = gemv_tensor_ref(lr.ple_value, ple_emb_buf_.data(), ple_value_buf_.data(), hs, n_heads * hdim);
    if (!st.is_ok()) return st;

    // 3. Grouped RMSNorm on key and query + per-stream signed-sqrt sigmoid gate
    const f32 inv_sqrt_hs = 1.0f / std::sqrt(static_cast<f32>(hs));
    for (u32 c = 0; c < hc; ++c) {
        const size_t off = static_cast<size_t>(c) * hs;
        cpu::rmsnorm_avx2(ple_key_buf_.data() + off, lr.ple_nk + off, ple_key_norm_buf_.data() + off, hs, qwen_cfg_.rms_norm_eps);
        cpu::rmsnorm_avx2(streams_inout.data() + off, lr.ple_nq + off, ple_qry_norm_buf_.data() + off, hs, qwen_cfg_.rms_norm_eps);
        f32 dot = 0.0f;
        for (u32 i = 0; i < hs; ++i) {
            dot += ple_key_norm_buf_[off + i] * ple_qry_norm_buf_[off + i];
        }
        const f32 s = dot * inv_sqrt_hs;
        const f32 mag = std::sqrt((std::max)(std::abs(s), 1e-6f));
        const f32 sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const f32 gate = 1.0f / (1.0f + std::exp(-(sgn * mag)));
        for (u32 i = 0; i < hs; ++i) {
            ple_gated_buf_[off + i] = ple_value_buf_[i] * gate;
        }
        cpu::rmsnorm_avx2(ple_gated_buf_.data() + off, lr.ple_nc + off, ple_norm_conv_buf_.data() + off, hs, qwen_cfg_.rms_norm_eps);
    }

    // 4. Dilated depthwise causal conv1d (kern=4, dil=ngram_size=3) + SiLU
    const u32 kern = qwen_cfg_.ple_conv_kernel_size;
    const u32 dil = n_gram;
    const u32 ring_len = static_cast<u32>(ple_conv_buf_.size() / hc_dim);
    std::memcpy(ple_conv_buf_.data() + static_cast<size_t>(ple_conv_pos_) * hc_dim,
                ple_norm_conv_buf_.data(), hc_dim * sizeof(f32));

    std::fill(ple_conv_out_buf_.begin(), ple_conv_out_buf_.end(), 0.0f);
    for (u32 k = 0; k < kern; ++k) {
        const u32 lag = (kern - 1 - k) * dil;
        if (lag <= token_history_.size() - 1) {
            const u32 slot = (ple_conv_pos_ + ring_len - (lag % ring_len)) % ring_len;
            const f32* hist_ptr = ple_conv_buf_.data() + static_cast<size_t>(slot) * hc_dim;
            for (u32 c = 0; c < hc_dim; ++c) {
                ple_conv_out_buf_[c] += hist_ptr[c] * ple_conv1d_f32_[static_cast<size_t>(c) * kern + k];
            }
        }
    }
    ple_conv_pos_ = (ple_conv_pos_ + 1) % ring_len;

    cpu::fast_silu_inplace_avx2(ple_conv_out_buf_.data(), hc_dim);
    for (u32 c = 0; c < hc_dim; ++c) {
        streams_inout[c] += ple_gated_buf_[c] + ple_conv_out_buf_[c];
    }
    if (cfg_.enable_profile && profiling_decode_phase_) {
        active_profile_.ple_compute_ms += elapsed_ms(t_ple_cmp0);
    }
    if (cfg_.dump_trace && token_history_.size() == 1) {
        printf("[TRACE] L1 ple_embd=[%.4f, %.4f, %.4f] ple_val=[%.4f, %.4f, %.4f] ple_conv=[%.4f, %.4f, %.4f]\n",
               ple_emb_buf_[0], ple_emb_buf_[1], ple_emb_buf_[2],
               ple_value_buf_[0], ple_value_buf_[1], ple_value_buf_[2],
               ple_conv_out_buf_[0], ple_conv_out_buf_[1], ple_conv_out_buf_[2]);
    }
    return Status::ok();
}

Status Qwen4Engine::run_ple_layer_batch(u32 layer_idx, const u32* token_ids, u32 batch_m, f32* streams_batch) {
    const size_t base_hist_len = token_history_.size();
    for (u32 m = 0; m < batch_m; ++m) {
        token_history_.push_back(token_ids[m]);
    }
    if (batch_m == 0 || !ple_pager_ || !ple_pager_->is_open() || !layer_refs_[layer_idx].has_ple) {
        return Status::ok();
    }
    const LayerTensorRefs& lr = layer_refs_[layer_idx];
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 n_gram = qwen_cfg_.ngram_size;
    const u32 per_gram = qwen_cfg_.heads_per_ngram;
    const u32 n_heads = (n_gram > 1) ? (n_gram - 1) * per_gram : 0;
    const u32 hdim = qwen_cfg_.ple_embed_dim;
    if (n_heads == 0 || qwen_cfg_.ple_layer_multipliers.size() < n_gram ||
        qwen_cfg_.ple_head_offsets.size() < n_heads ||
        qwen_cfg_.ple_head_vocab_sizes.size() < n_heads) {
        return Status::ok();
    }

    // 1. Compute all batch_m * n_heads n-gram row byte offsets with EOS reset
    const u32 eos = qwen_cfg_.ple_eos_token_id;
    const u64 row_bytes = cpu::ggml_row_bytes(ple_type_id_, hdim);
    for (u32 m = 0; m < batch_m; ++m) {
        const size_t eff_len = base_hist_len + static_cast<size_t>(m) + 1u;
        std::fill(ple_ctx_buf_.begin(), ple_ctx_buf_.end(), eos);
        ple_ctx_buf_[0] = token_history_[eff_len - 1u];
        bool cut = false;
        for (u32 s = 1; s < n_gram; ++s) {
            u32 t = eos;
            if (!cut && eff_len > s) {
                t = token_history_[eff_len - 1u - s];
                if (t == eos) cut = true;
            } else {
                cut = true;
            }
            ple_ctx_buf_[s] = cut ? eos : t;
        }
        u64* off_m = ple_offsets_batch_.data() + static_cast<size_t>(m) * n_heads;
        for (u32 n = 2; n <= n_gram; ++n) {
            u64 mixed = static_cast<u64>(ple_ctx_buf_[0]) * qwen_cfg_.ple_layer_multipliers[0];
            for (u32 j = 1; j < n; ++j) {
                mixed ^= static_cast<u64>(ple_ctx_buf_[j]) * qwen_cfg_.ple_layer_multipliers[j];
            }
            const u32 base = (n - 2) * per_gram;
            for (u32 g = 0; g < per_gram; ++g) {
                const u32 hi = base + g;
                const u64 row_idx = (mixed % qwen_cfg_.ple_head_vocab_sizes[hi]) + qwen_cfg_.ple_head_offsets[hi];
                off_m[hi] = row_idx * row_bytes;
            }
        }
    }

    // Single batched I/O read across all batch_m * n_heads rows
    const u32 total_rows = batch_m * n_heads;
    Status rst = ple_pager_->read_rows_batch(
        ple_offsets_batch_.data(), total_rows, row_bytes, ple_raw_rows_batch_.data());
    if (!rst.is_ok()) return rst;

    // Parallel IQ4_NL dequantization across batch_m * n_heads rows
    if (total_rows >= 4u && pool_) {
        std::atomic<bool> dequant_ok{true};
        pool_->parallel_for(0, total_rows, [&](u64 idx) {
            const size_t r = static_cast<size_t>(idx);
            Status dst = dequantize_row_to_f32(
                static_cast<GGMLType>(ple_type_id_),
                ple_raw_rows_batch_.data() + r * row_bytes,
                ple_emb_batch_.data() + r * hdim,
                hdim);
            if (!dst.is_ok()) {
                dequant_ok.store(false, std::memory_order_relaxed);
            }
        });
        if (!dequant_ok.load(std::memory_order_relaxed)) {
            return Status::error(StatusCode::InternalError, "PLE dequantize_row_to_f32 failed in run_ple_layer_batch");
        }
    } else {
        for (u32 r = 0; r < total_rows; ++r) {
            Status dst = dequantize_row_to_f32(
                static_cast<GGMLType>(ple_type_id_),
                ple_raw_rows_batch_.data() + static_cast<size_t>(r) * row_bytes,
                ple_emb_batch_.data() + static_cast<size_t>(r) * hdim,
                hdim);
            if (!dst.is_ok()) return dst;
        }
    }

    // 2. Batched projections: key [batch_m, hc_dim] and value [batch_m, hs]
    Status st = gemm_tensor_ref(lr.ple_key, ple_emb_batch_.data(), ple_key_batch_.data(), batch_m, hc_dim, n_heads * hdim);
    if (!st.is_ok()) return st;
    st = gemm_tensor_ref(lr.ple_value, ple_emb_batch_.data(), ple_value_batch_.data(), batch_m, hs, n_heads * hdim);
    if (!st.is_ok()) return st;

    // 3. Parallel grouped RMSNorms (ple_nk, ple_nq, dot+sigmoid gate, ple_nc) across m = 0..batch_m-1
    const f32 inv_sqrt_hs = 1.0f / std::sqrt(static_cast<f32>(hs));
    auto norm_and_gate_token = [&](u32 m) {
        const f32* key_m = ple_key_batch_.data() + static_cast<size_t>(m) * hc_dim;
        const f32* val_m = ple_value_batch_.data() + static_cast<size_t>(m) * hs;
        const f32* strm_m = streams_batch + static_cast<size_t>(m) * hc_dim;
        f32* key_norm_m = ple_key_norm_batch_.data() + static_cast<size_t>(m) * hc_dim;
        f32* qry_norm_m = ple_qry_norm_batch_.data() + static_cast<size_t>(m) * hc_dim;
        f32* gated_m = ple_gated_batch_.data() + static_cast<size_t>(m) * hc_dim;
        f32* norm_conv_m = ple_norm_conv_batch_.data() + static_cast<size_t>(m) * hc_dim;

        for (u32 c = 0; c < hc; ++c) {
            const size_t off = static_cast<size_t>(c) * hs;
            cpu::rmsnorm_avx2(key_m + off, lr.ple_nk + off, key_norm_m + off, hs, qwen_cfg_.rms_norm_eps);
            cpu::rmsnorm_avx2(strm_m + off, lr.ple_nq + off, qry_norm_m + off, hs, qwen_cfg_.rms_norm_eps);
            f32 dot = 0.0f;
            for (u32 i = 0; i < hs; ++i) {
                dot += key_norm_m[off + i] * qry_norm_m[off + i];
            }
            const f32 s = dot * inv_sqrt_hs;
            const f32 mag = std::sqrt((std::max)(std::abs(s), 1e-6f));
            const f32 sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const f32 gate = 1.0f / (1.0f + std::exp(-(sgn * mag)));
            for (u32 i = 0; i < hs; ++i) {
                gated_m[off + i] = val_m[i] * gate;
            }
            cpu::rmsnorm_avx2(gated_m + off, lr.ple_nc + off, norm_conv_m + off, hs, qwen_cfg_.rms_norm_eps);
        }
    };
    if (batch_m >= 4u && pool_) {
        pool_->parallel_for(0, batch_m, [&](u64 m_idx) {
            norm_and_gate_token(static_cast<u32>(m_idx));
        });
    } else {
        for (u32 m = 0; m < batch_m; ++m) {
            norm_and_gate_token(m);
        }
    }

    // 4. Sequential 4-tap dilated depthwise causal conv1d (kern=4, dil=ngram_size=3) over m = 0..batch_m-1
    const u32 kern = qwen_cfg_.ple_conv_kernel_size;
    const u32 dil = n_gram;
    const u32 ring_len = static_cast<u32>(ple_conv_buf_.size() / hc_dim);
    std::fill(ple_conv_out_batch_.begin(),
              ple_conv_out_batch_.begin() + static_cast<size_t>(batch_m) * hc_dim,
              0.0f);

    for (u32 m = 0; m < batch_m; ++m) {
        const size_t eff_len = base_hist_len + static_cast<size_t>(m) + 1u;
        const f32* norm_conv_m = ple_norm_conv_batch_.data() + static_cast<size_t>(m) * hc_dim;
        f32* conv_out_m = ple_conv_out_batch_.data() + static_cast<size_t>(m) * hc_dim;

        std::memcpy(ple_conv_buf_.data() + static_cast<size_t>(ple_conv_pos_) * hc_dim,
                    norm_conv_m, hc_dim * sizeof(f32));

        for (u32 k = 0; k < kern; ++k) {
            const u32 lag = (kern - 1 - k) * dil;
            if (lag <= eff_len - 1u) {
                const u32 slot = (ple_conv_pos_ + ring_len - (lag % ring_len)) % ring_len;
                const f32* hist_ptr = ple_conv_buf_.data() + static_cast<size_t>(slot) * hc_dim;
                for (u32 c = 0; c < hc_dim; ++c) {
                    conv_out_m[c] += hist_ptr[c] * ple_conv1d_f32_[static_cast<size_t>(c) * kern + k];
                }
            }
        }
        ple_conv_pos_ = (ple_conv_pos_ + 1u) % ring_len;
    }

    // Parallel SiLU + residual add into streams_batch
    auto silu_and_add_token = [&](u32 m) {
        f32* conv_out_m = ple_conv_out_batch_.data() + static_cast<size_t>(m) * hc_dim;
        const f32* gated_m = ple_gated_batch_.data() + static_cast<size_t>(m) * hc_dim;
        f32* strm_m = streams_batch + static_cast<size_t>(m) * hc_dim;
        cpu::fast_silu_inplace_avx2(conv_out_m, hc_dim);
        for (u32 c = 0; c < hc_dim; ++c) {
            strm_m[c] += gated_m[c] + conv_out_m[c];
        }
    };
    if (batch_m >= 4u && pool_) {
        pool_->parallel_for(0, batch_m, [&](u64 m_idx) {
            silu_and_add_token(static_cast<u32>(m_idx));
        });
    } else {
        for (u32 m = 0; m < batch_m; ++m) {
            silu_and_add_token(m);
        }
    }

    if (cfg_.dump_trace && base_hist_len == 0) {
        printf("[TRACE] L1 ple_embd=[%.4f, %.4f, %.4f] ple_val=[%.4f, %.4f, %.4f] ple_conv=[%.4f, %.4f, %.4f]\n",
               ple_emb_batch_[0], ple_emb_batch_[1], ple_emb_batch_[2],
               ple_value_batch_[0], ple_value_batch_[1], ple_value_batch_[2],
               ple_conv_out_batch_[0], ple_conv_out_batch_[1], ple_conv_out_batch_[2]);
    }
    return Status::ok();
}

Status Qwen4Engine::forward_token(u32 token_id, u32 pos, bool compute_logits) {
    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;

    if (token_id >= qwen_cfg_.vocab_size) {
        return Status::error(StatusCode::BoundsError, "token_id out of vocab range");
    }
    token_history_.push_back(token_id);

    const bool prof = cfg_.enable_profile && profiling_decode_phase_;
    const bool prof_prefill = (cfg_.enable_profile || cfg_.prefill_stats) && !profiling_decode_phase_;
    const auto t_embd0 = std::chrono::steady_clock::now();
    // 1. Token embedding lookup (token_embd.weight is Q8_0 [hs, vocab_size])
    const u8* row_ptr = token_embd_ref_.data + static_cast<u64>(token_id) * token_embd_row_bytes_;
    Status st = dequantize_row_to_f32(token_embd_ref_.info->type, row_ptr, tok_emb_buf_.data(), hs);
    if (!st.is_ok()) return st;

    if (cfg_.dump_trace && pos == 0) {
        printf("[TRACE] tok_id=%u emb=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
               token_id, tok_emb_buf_[0], tok_emb_buf_[1], tok_emb_buf_[2],
               tok_emb_buf_[hs - 3], tok_emb_buf_[hs - 2], tok_emb_buf_[hs - 1]);
    }

    for (u32 b = 0; b < hc; ++b) {
        std::memcpy(streams_.data() + static_cast<size_t>(b) * hs, tok_emb_buf_.data(), hs * sizeof(f32));
    }
    if (prof) {
        active_profile_.embd_ms += elapsed_ms(t_embd0);
    }

    // 2. 40 Transformer / Hybrid Layers
    bool gpu_dn_stepped = false;
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        const LayerTensorRefs& lr = layer_refs_[l];

        // 2a. PLE N-gram injection BEFORE attention at PLE layer (layer 1)
        if (qwen_cfg_.has_ple_layer(l)) {
            const auto t_ple0 = std::chrono::steady_clock::now();
            st = run_ple_layer(l, streams_);
            if (!st.is_ok()) return st;
            if (prof_prefill) active_profile_.prefill_ple_ms += elapsed_ms(t_ple0);
        }

        // 2b. Hyper-Connection Attention Mix
        const auto t_hc0 = std::chrono::steady_clock::now();
        st = run_hyper_conn_mix_ref(
            lr.hc_attn_norm, lr.hc_attn_down, lr.hc_attn_up, true,
            streams_, layer_in_, inject_w_buf_);
        if (!st.is_ok()) return st;
        if (prof) active_profile_.hc_mix_combine_ms += elapsed_ms(t_hc0);
        if (prof_prefill) active_profile_.prefill_hc_ms += elapsed_ms(t_hc0);
        if (dflash2_loaded_ && dflash2_capture_.tap_index(l) >= 0) {
            (void)dflash2_capture_.capture_layer(l, layer_in_.data(), 1u, hs);
        }
        if (cfg_.dump_trace && pos == 0 && l < 5) {
            printf("[TRACE] L%u hc_mixed_attn=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f] inject=[%.4f, %.4f, %.4f, %.4f]\n",
                   l, layer_in_[0], layer_in_[1], layer_in_[2],
                   layer_in_[hs - 3], layer_in_[hs - 2], layer_in_[hs - 1],
                   inject_w_buf_[0], inject_w_buf_[1], inject_w_buf_[2], inject_w_buf_[3]);
        }

        // 2b. Attention or Gated DeltaNet
        if (qwen_cfg_.is_full_attention_layer(l)) {
            const auto t_ap0 = std::chrono::steady_clock::now();
            const u32 n_heads = qwen_cfg_.num_attention_heads;
            const u32 n_kv = qwen_cfg_.num_key_value_heads;
            const u32 hdim = qwen_cfg_.head_dim;
            const u32 q_dim = n_heads * hdim;   // 4096
            const u32 kv_dim = n_kv * hdim;     // 512

            const bool q_on_gpu = (lr.attn_q.vram.ptr != nullptr && cuda_ && cuda_->is_available());
            if (q_on_gpu) {
                gpu_ops_ += 1;
                st = cuda_->gemv_resident_async(
                    lr.attn_q.vram, lr.attn_q.type_id, layer_in_.data(), q_dim * 2, hs);
                if (!st.is_ok()) return st;
                // Compute small K/V/Indexer projections on CPU concurrently while GPU executes attn_q
                cpu_ops_ += 4;
                if (!(st = cpu::gemv_quant_avx2(*pool_, lr.attn_k.type_id, lr.attn_k.data, layer_in_.data(), k_buf_.data(), kv_dim, hs)).is_ok()) return st;
                if (!(st = cpu::gemv_quant_avx2(*pool_, lr.attn_v.type_id, lr.attn_v.data, layer_in_.data(), v_buf_.data(), kv_dim, hs)).is_ok()) return st;
                if (!(st = cpu::gemv_quant_avx2(*pool_, lr.indexer_q.type_id, lr.indexer_q.data, layer_in_.data(), idx_q_buf_.data(), idx_q_buf_.size(), hs)).is_ok()) return st;
                if (!(st = cpu::gemv_quant_avx2(*pool_, lr.indexer_k.type_id, lr.indexer_k.data, layer_in_.data(), idx_k_buf_.data(), idx_k_buf_.size(), hs)).is_ok()) return st;
                st = cuda_->gemv_resident_finish(q_and_gate_buf_.data(), q_dim * 2);
                if (!st.is_ok()) return st;
            } else {
                st = gemv_tensor_ref(lr.attn_k, layer_in_.data(), k_buf_.data(), kv_dim, hs);
                if (!st.is_ok()) return st;
                st = gemv_tensor_ref(lr.attn_v, layer_in_.data(), v_buf_.data(), kv_dim, hs);
                if (!st.is_ok()) return st;
                st = gemv_tensor_ref(lr.indexer_q, layer_in_.data(), idx_q_buf_.data(), idx_q_buf_.size(), hs);
                if (!st.is_ok()) return st;
                st = gemv_tensor_ref(lr.indexer_k, layer_in_.data(), idx_k_buf_.data(), idx_k_buf_.size(), hs);
                if (!st.is_ok()) return st;
                st = gemv_tensor_ref(lr.attn_q, layer_in_.data(), q_and_gate_buf_.data(), q_dim * 2, hs);
                if (!st.is_ok()) return st;
            }
            for (u32 h = 0; h < n_heads; ++h) {
                std::memcpy(q_buf_.data() + static_cast<size_t>(h) * hdim,
                            q_and_gate_buf_.data() + static_cast<size_t>(h) * 2 * hdim,
                            hdim * sizeof(f32));
                std::memcpy(gate_buf_.data() + static_cast<size_t>(h) * hdim,
                            q_and_gate_buf_.data() + (static_cast<size_t>(h) * 2 + 1) * hdim,
                            hdim * sizeof(f32));
            }

            attention::QwenSparseAttnParams ap;
            ap.num_heads = n_heads;
            ap.num_kv_heads = n_kv;
            ap.head_dim = hdim;
            ap.rot_dim = qwen_cfg_.rot_dim();
            ap.rope_theta = qwen_cfg_.rope_theta;
            ap.rope_interleaved = qwen_cfg_.mrope_interleaved;
            ap.rms_norm_eps = qwen_cfg_.rms_norm_eps;
            ap.indexer_n_heads = qwen_cfg_.indexer_n_heads;
            ap.indexer_kv_heads = qwen_cfg_.indexer_kv_heads;
            ap.indexer_head_dim = qwen_cfg_.indexer_head_dim;
            ap.indexer_budget = qwen_cfg_.indexer_budget;
            ap.apply_qk_norm = true;
            ap.q_norm_weight = lr.attn_q_norm;
            ap.k_norm_weight = lr.attn_k_norm;

            if (prof) active_profile_.attn_proj_ms += elapsed_ms(t_ap0);
            const auto t_ac0 = std::chrono::steady_clock::now();
            st = attention::qwen_sparse_attention_step(
                kv_states_[l], ap, pos,
                q_buf_.data(), k_buf_.data(), v_buf_.data(),
                gate_buf_.data(),
                idx_q_buf_.data(), idx_k_buf_.data(),
                attn_val_buf_.data());
            if (!st.is_ok()) return st;
            if (prof) active_profile_.attn_core_ms += elapsed_ms(t_ac0);

            const auto t_ap1 = std::chrono::steady_clock::now();
            st = gemv_tensor_ref(lr.attn_output, attn_val_buf_.data(), attn_out_.data(), hs, q_dim);
            if (!st.is_ok()) return st;
            if (prof) active_profile_.attn_proj_ms += elapsed_ms(t_ap1);
            if (prof_prefill) active_profile_.prefill_attn_ms += elapsed_ms(t_ap0);
        } else {
            const auto t_dp0 = std::chrono::steady_clock::now();
            const u32 key_dim = qwen_cfg_.linear_num_key_heads * qwen_cfg_.linear_key_head_dim;   // 2048
            const u32 val_dim = qwen_cfg_.linear_num_value_heads * qwen_cfg_.linear_value_head_dim; // 4096
            const u32 conv_dim = 2u * key_dim + val_dim; // 8192

            bool dn_ran_on_gpu = false;
#ifdef WININFER_ENABLE_CUDA
            static const bool gpu_dn_decode_disabled = []() {
                const char* v = std::getenv("WININFER_DISABLE_GPU_DN_DECODE_C068");
                return v != nullptr && v[0] == '1';
            }();
            if (!gpu_dn_decode_disabled && gpu_dn_ && gpu_dn_->is_ready() &&
                profiling_decode_phase_ && !dflash2_loaded_) {
                if (!gpu_dn_states_synced_) {
                    for (u32 sl = 0; sl < qwen_cfg_.num_hidden_layers; ++sl) {
                        if (qwen_cfg_.is_full_attention_layer(sl)) continue;
                        const u32 sdn = layer_to_dn_idx_[sl];
                        gpu_dn_->upload_state(sdn,
                                              deltanet_states_[sl].recurrent_state.data(),
                                              deltanet_states_[sl].conv_buffer.data(),
                                              deltanet_states_[sl].conv_pos);
                    }
                    gpu_dn_states_synced_ = true;
                }
                const u32 dn_idx = layer_to_dn_idx_[l];
                const f32* ba_ptr = nullptr;
                if (!gpu_dn_->has_beta_alpha(dn_idx)) {
                    st = gemv_tensor_ref(lr.ssm_beta_alpha, layer_in_.data(), beta_alpha_buf_.data(),
                                         qwen_cfg_.linear_num_value_heads * 2u, hs);
                    if (!st.is_ok()) return st;
                    ba_ptr = beta_alpha_buf_.data();
                }
                if (prof) active_profile_.deltanet_proj_ms += elapsed_ms(t_dp0);
                const auto t_dg0 = std::chrono::steady_clock::now();
                if (!gpu_dn_->forward_batch(dn_idx, 1u, layer_in_.data(),
                                            ba_ptr, attn_out_.data())) {
                    return Status::error(StatusCode::InvalidArgument, "GpuDeltaNet forward_batch failed");
                }
                gpu_dn_stepped = true;
                if (prof) {
                    active_profile_.deltanet_proj_ms += elapsed_ms(t_dg0);
                }
                if (prof_prefill) active_profile_.prefill_deltanet_ms += elapsed_ms(t_dp0);
                dn_ran_on_gpu = true;
            }
#endif
            if (!dn_ran_on_gpu) {
            const bool qkvg_on_gpu = (lr.attn_qkv_gate.vram.ptr != nullptr && cuda_ && cuda_->is_available());
            if (qkvg_on_gpu) {
                gpu_ops_ += 1;
                st = cuda_->gemv_resident_async(
                    lr.attn_qkv_gate.vram, lr.attn_qkv_gate.type_id, layer_in_.data(), conv_dim + val_dim, hs);
                if (!st.is_ok()) return st;
                cpu_ops_ += 1;
                st = cpu::gemv_quant_avx2(
                    *pool_, lr.ssm_beta_alpha.type_id, lr.ssm_beta_alpha.data,
                    layer_in_.data(), beta_alpha_buf_.data(), qwen_cfg_.linear_num_value_heads * 2, hs);
                if (!st.is_ok()) return st;
                st = cuda_->gemv_resident_finish(qkv_gate_buf_.data(), conv_dim + val_dim);
                if (!st.is_ok()) return st;
            } else {
                st = gemv_tensor_ref(lr.attn_qkv_gate, layer_in_.data(), qkv_gate_buf_.data(), conv_dim + val_dim, hs);
                if (!st.is_ok()) return st;
                st = gemv_tensor_ref(lr.ssm_beta_alpha, layer_in_.data(), beta_alpha_buf_.data(),
                                     qwen_cfg_.linear_num_value_heads * 2, hs);
                if (!st.is_ok()) return st;
            }

            recurrent::DeltaNetParams dp;
            dp.num_key_heads = qwen_cfg_.linear_num_key_heads;
            dp.num_value_heads = qwen_cfg_.linear_num_value_heads;
            dp.key_head_dim = qwen_cfg_.linear_key_head_dim;
            dp.value_head_dim = qwen_cfg_.linear_value_head_dim;
            dp.conv_kernel_dim = qwen_cfg_.linear_conv_kernel_dim;
            dp.rms_norm_eps = qwen_cfg_.rms_norm_eps;
            dp.conv1d_weight = lr.ssm_conv1d;
            dp.a_log = lr.ssm_a;
            dp.dt_bias = lr.ssm_dt_bias;
            dp.norm_weight = lr.ssm_norm;
            dp.a_is_precomputed_neg_exp = true;
            dp.gate_is_sigmoid = true;

            if (cfg_.dump_trace && pos == 0 && l == 0) {
                printf("[TRACE] L0 qkvz=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                       qkv_gate_buf_[0], qkv_gate_buf_[1], qkv_gate_buf_[2],
                       qkv_gate_buf_[conv_dim + val_dim - 3], qkv_gate_buf_[conv_dim + val_dim - 2], qkv_gate_buf_[conv_dim + val_dim - 1]);
                printf("[TRACE] L0 ba=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                       beta_alpha_buf_[0], beta_alpha_buf_[1], beta_alpha_buf_[2],
                       beta_alpha_buf_[61], beta_alpha_buf_[62], beta_alpha_buf_[63]);
            }
            if (prof) active_profile_.deltanet_proj_ms += elapsed_ms(t_dp0);
            const auto t_dc0 = std::chrono::steady_clock::now();
            st = recurrent::deltanet_step_mt(
                *pool_,
                deltanet_states_[l], dp,
                qkv_gate_buf_.data(),
                beta_alpha_buf_.data() + qwen_cfg_.linear_num_value_heads,
                beta_alpha_buf_.data(),
                qkv_gate_buf_.data() + conv_dim,
                ssm_val_buf_.data());
            if (!st.is_ok()) return st;
            if (prof) active_profile_.deltanet_core_ms += elapsed_ms(t_dc0);
            if (cfg_.dump_trace && pos == 0 && l == 0) {
                printf("[TRACE] L0 ssm_val=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                       ssm_val_buf_[0], ssm_val_buf_[1], ssm_val_buf_[2],
                       ssm_val_buf_[val_dim - 3], ssm_val_buf_[val_dim - 2], ssm_val_buf_[val_dim - 1]);
            }

            const auto t_dp1 = std::chrono::steady_clock::now();
            st = gemv_tensor_ref(lr.ssm_out, ssm_val_buf_.data(), attn_out_.data(), hs, val_dim);
            if (!st.is_ok()) return st;
            if (prof) active_profile_.deltanet_proj_ms += elapsed_ms(t_dp1);
            if (prof_prefill) active_profile_.prefill_deltanet_ms += elapsed_ms(t_dp0);
            }
        }

        // 2c. Hyper-Connection Attention Combine
        if (cfg_.dump_trace && pos == 0 && l < 3) {
            printf("[TRACE] L%u attn_out=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                   l, attn_out_[0], attn_out_[1], attn_out_[2],
                   attn_out_[hs - 3], attn_out_[hs - 2], attn_out_[hs - 1]);
        }
        const auto t_hc1 = std::chrono::steady_clock::now();
        run_hyper_conn_combine(attn_out_, inject_w_buf_, streams_);
        if (cfg_.dump_trace && pos == 0 && l < 3) {
            printf("[TRACE] L%u hc_combine_attn=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                   l, streams_[0], streams_[1], streams_[2],
                   streams_[hc * hs - 3], streams_[hc * hs - 2], streams_[hc * hs - 1]);
        }

        // 2d. Hyper-Connection FFN Mix
        st = run_hyper_conn_mix_ref(
            lr.hc_ffn_norm, lr.hc_ffn_down, lr.hc_ffn_up, true,
            streams_, layer_in_, inject_w_buf_);
        if (!st.is_ok()) return st;
        if (prof) active_profile_.hc_mix_combine_ms += elapsed_ms(t_hc1);
        if (prof_prefill) active_profile_.prefill_hc_ms += elapsed_ms(t_hc1);

        // 2e. MoE Layer (256 routed Q4_K experts top-8 + 1 shared Q8_0 expert)
        const auto t_moe0 = std::chrono::steady_clock::now();
        moe_ws_.layer_idx = l;
        moe_ws_.is_speculative = false;
        moe_ws_.profile_timing = prof;
        st = moe::run_moe_layer(*pool_, lr.moe, layer_in_.data(), moe_out_.data(), moe_ws_);
        if (!st.is_ok()) return st;
        if (prof) active_profile_.moe_total_ms += elapsed_ms(t_moe0);
        if (prof_prefill) active_profile_.prefill_moe_ms += elapsed_ms(t_moe0);
        cpu_ops_ += 26;

        // 2f. Hyper-Connection FFN Combine
        if (cfg_.dump_trace && pos == 0 && l < 3) {
            printf("[TRACE] L%u moe_out=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                   l, moe_out_[0], moe_out_[1], moe_out_[2],
                   moe_out_[hs - 3], moe_out_[hs - 2], moe_out_[hs - 1]);
        }
        const auto t_hc2 = std::chrono::steady_clock::now();
        run_hyper_conn_combine(moe_out_, inject_w_buf_, streams_);
        if (prof) active_profile_.hc_mix_combine_ms += elapsed_ms(t_hc2);
        if (prof_prefill) active_profile_.prefill_hc_ms += elapsed_ms(t_hc2);
        if (cfg_.dump_trace && pos == 0 && l < 5) {
            printf("[TRACE] L%u l_last=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
                   l, streams_[0], streams_[1], streams_[2],
                   streams_[hc * hs - 3], streams_[hc * hs - 2], streams_[hc * hs - 1]);
        }
    }
#ifdef WININFER_ENABLE_CUDA
    // commit() advances every layer's state slot, so it runs once per token, after all layers.
    if (gpu_dn_stepped) {
        gpu_dn_->commit(0u);
    }
#endif

    if (!compute_logits) {
        return Status::ok();
    }

    // 3. Output Hyper-Connection Final Mixer + LM Head [2048 -> 248320]
    const auto t_ohc0 = std::chrono::steady_clock::now();
    st = run_hyper_conn_mix_ref(
        output_hc_norm_ptr_, output_hc_down_ref_, output_hc_up_ref_, false,
        streams_, layer_in_, inject_w_buf_);
    if (!st.is_ok()) return st;
    if (prof) active_profile_.output_hc_ms += elapsed_ms(t_ohc0);
    if (prof_prefill) active_profile_.prefill_hc_ms += elapsed_ms(t_ohc0);
    if (cfg_.dump_trace && pos == 0) {
        printf("[TRACE] result_norm=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
               layer_in_[0], layer_in_[1], layer_in_[2],
               layer_in_[hs - 3], layer_in_[hs - 2], layer_in_[hs - 1]);
    }

    const auto t_lm0 = std::chrono::steady_clock::now();
    st = gemv_tensor_ref(output_weight_ref_, layer_in_.data(), logits_.data(), qwen_cfg_.vocab_size, hs);
    if (!st.is_ok()) return st;
    if (prof) active_profile_.lm_head_ms += elapsed_ms(t_lm0);
    if (prof_prefill) active_profile_.prefill_lm_head_ms += elapsed_ms(t_lm0);
    if (cfg_.dump_trace && pos == 0) {
        printf("[TRACE] result_output=[%.4f, %.4f, %.4f ... %.4f, %.4f, %.4f]\n",
               logits_[0], logits_[1], logits_[2],
               logits_[qwen_cfg_.vocab_size - 3], logits_[qwen_cfg_.vocab_size - 2], logits_[qwen_cfg_.vocab_size - 1]);
    }

    return Status::ok();
}

Status Qwen4Engine::forward_tokens_batch(
    const u32* token_ids,
    u32 batch_m,
    u32 start_pos,
    bool compute_last_logits,
    f32* out_all_logits,
    bool save_mtp_checkpoints) {
    if (batch_m == 0) {
        return Status::ok();
    }
    if (batch_m == 1) {
        const bool need = compute_last_logits || (out_all_logits != nullptr);
        Status st = forward_token(token_ids[0], start_pos, need);
        if (!st.is_ok()) return st;
        if (out_all_logits != nullptr) {
            std::memcpy(out_all_logits, logits_.data(), qwen_cfg_.vocab_size * sizeof(f32));
        }
        return Status::ok();
    }
    if (save_mtp_checkpoints && batch_m > 1u) {
        allocate_mtp_checkpoints(batch_m - 1u);
    }

    const u32 hs = qwen_cfg_.hidden_size;
    const u32 hc = qwen_cfg_.hc_count;
    const u32 hc_dim = hc * hs;
    const u32 lr = qwen_cfg_.hc_lowrank;
    const f32 inv_hc = 1.0f / static_cast<f32>(hc);

    for (u32 m = 0; m < batch_m; ++m) {
        if (token_ids[m] >= qwen_cfg_.vocab_size) {
            return Status::error(StatusCode::BoundsError, "token_id out of vocab range");
        }
    }

    ensure_batch_buffers(batch_m);

    // 1. Token embeddings [M, hc_dim]
    for (u32 m = 0; m < batch_m; ++m) {
        const u8* row_ptr = token_embd_ref_.data + static_cast<u64>(token_ids[m]) * token_embd_row_bytes_;
        Status st = dequantize_row_to_f32(token_embd_ref_.info->type, row_ptr, tok_emb_buf_.data(), hs);
        if (!st.is_ok()) return st;
        f32* dst_m = streams_batch_.data() + static_cast<size_t>(m) * hc_dim;
        for (u32 b = 0; b < hc; ++b) {
            std::memcpy(dst_m + static_cast<size_t>(b) * hs, tok_emb_buf_.data(), hs * sizeof(f32));
        }
    }

    const bool prof_prefill = (cfg_.enable_profile || cfg_.prefill_stats) && !profiling_decode_phase_;
    const bool prof_decode_batch = profiling_decode_phase_ &&
        (cfg_.enable_profile || cfg_.prefill_stats || cfg_.moe_stats || cfg_.deltanet_stats);
    if (prof_decode_batch) {
        active_profile_.verify_batches += 1;
        active_profile_.verify_tokens += batch_m;
    }
    bool history_pushed = false;

    auto run_hc_mix_batch = [&](const f32* norm_w, const cuda::VramAllocation& norm_vram,
                                const TensorViewRef& down_ref, const TensorViewRef& up_ref,
                                bool has_inject) -> Status {
        const auto t_hc0 = std::chrono::steady_clock::now();
        const u32 down_rows = has_inject ? (lr + hc) : lr;
        static const bool kGpuChainE2 = []() {
            const char* v = std::getenv("WININFER_GPU_CHAIN_E2");
            return v != nullptr && v[0] == '1';
        }();
        static const bool kDisableGpuHcNorm = []() {
            const char* v = std::getenv("WININFER_DISABLE_GPU_HC_NORM");
            return v != nullptr && v[0] == '1';
        }();
        const bool can_fuse_gpu =
            ((kGpuChainE2 && batch_m <= 4u) || (batch_m >= 16u && batch_m <= 1024u)) &&
            down_ref.vram.ptr != nullptr && up_ref.vram.ptr != nullptr &&
            cuda_ && cuda_->is_available();
        if (can_fuse_gpu) {
            const bool use_gpu_norm = (!kDisableGpuHcNorm && norm_vram.valid());
            if (!use_gpu_norm) {
                auto norm_token = [&](u32 m) {
                    const f32* sm = streams_batch_.data() + static_cast<size_t>(m) * hc_dim;
                    f32* xm = hc_xn_batch_.data() + static_cast<size_t>(m) * hc_dim;
                    for (u32 c = 0; c < hc; ++c) {
                        cpu::rmsnorm_avx2(sm + static_cast<size_t>(c) * hs, norm_w + static_cast<size_t>(c) * hs,
                                          xm + static_cast<size_t>(c) * hs, hs, qwen_cfg_.rms_norm_eps);
                    }
                };
                if (batch_m >= 8u) {
                    pool_->parallel_for(0, batch_m, [&](u64 m_idx) { norm_token(static_cast<u32>(m_idx)); });
                } else {
                    for (u32 m = 0; m < batch_m; ++m) norm_token(m);
                }
            }
            const u32 sub_cap = 256u;
            const f32* src_base = use_gpu_norm ? streams_batch_.data() : hc_xn_batch_.data();
            gpu_ops_ += 2u * batch_m;
            for (u32 off = 0u; off < batch_m; off += sub_cap) {
                const u32 sub = (std::min<u32>)(sub_cap, batch_m - off);
                Status st = cuda_->hc_mix_fused_batch_sync(
                    down_ref.vram, down_ref.gpu_type_id(),
                    up_ref.vram, up_ref.gpu_type_id(),
                    has_inject,
                    src_base + static_cast<size_t>(off) * hc_dim,
                    layer_in_batch_.data() + static_cast<size_t>(off) * hs,
                    has_inject ? (inject_w_batch_.data() + static_cast<size_t>(off) * hc) : nullptr,
                    sub, hc, hs, lr,
                    use_gpu_norm ? &norm_vram : nullptr,
                    qwen_cfg_.rms_norm_eps);
                if (!st.is_ok()) return st;
            }
            if (prof_prefill) active_profile_.prefill_hc_ms += elapsed_ms(t_hc0);
            if (prof_decode_batch) active_profile_.verify_hc_ms += elapsed_ms(t_hc0);
            return Status::ok();
        }
        auto norm_token = [&](u32 m) {
            const f32* sm = streams_batch_.data() + static_cast<size_t>(m) * hc_dim;
            f32* xm = hc_xn_batch_.data() + static_cast<size_t>(m) * hc_dim;
            for (u32 c = 0; c < hc; ++c) {
                cpu::rmsnorm_avx2(sm + static_cast<size_t>(c) * hs, norm_w + static_cast<size_t>(c) * hs,
                                  xm + static_cast<size_t>(c) * hs, hs, qwen_cfg_.rms_norm_eps);
            }
        };
        if (batch_m >= 4u) {
            pool_->parallel_for(0, batch_m, [&](u64 m_idx) {
                norm_token(static_cast<u32>(m_idx));
            });
        } else {
            for (u32 m = 0; m < batch_m; ++m) {
                norm_token(m);
            }
        }
        // Prefill-only GPU HC (Campaign E2 Part 3a): use VRAM-resident HC projections for
        // prefill chunks (batch_m >= 16) to cut TTFT, and keep CPU AVX2 for decode (batch_m < 16)
        // to avoid synchronous WDDM H2D/D2H roundtrips per verify step.
        auto run_hc_gemm = [&](const TensorViewRef& ref, const f32* x_ptr, f32* y_ptr, u32 rows, u32 cols) -> Status {
            if (batch_m < 16u) {
                cpu_ops_ += batch_m;
                return cpu::gemm_quant_avx2_ex(
                    *pool_, ref.type_id, ref.data, x_ptr, y_ptr, batch_m, rows, cols, cfg_.gemm_config, nullptr);
            }
            return gemm_tensor_ref(ref, x_ptr, y_ptr, batch_m, rows, cols);
        };
        Status st = run_hc_gemm(down_ref, hc_xn_batch_.data(), hc_down_batch_.data(), down_rows, hc_dim);
        if (!st.is_ok()) return st;

        auto silu_token = [&](u32 m) {
            f32* dm = hc_down_batch_.data() + static_cast<size_t>(m) * down_rows;
            if (has_inject) {
                f32* im = inject_w_batch_.data() + static_cast<size_t>(m) * hc;
                for (u32 c = 0; c < hc; ++c) {
                    im[c] = dm[lr + c];
                }
            }
            for (u32 i = 0; i < lr; ++i) {
                dm[i] *= inv_hc;
            }
            cpu::fast_silu_inplace_avx2(dm, lr);
        };
        // Campaign 012: silu_token touches only batch_m * lr floats (32 KiB at M=32);
        // run inline to eliminate a full ThreadPool barrier per HC mix.
        for (u32 m = 0; m < batch_m; ++m) {
            silu_token(m);
        }
        if (down_rows > lr) {
            for (u32 m = 1; m < batch_m; ++m) {
                const f32* src = hc_down_batch_.data() + static_cast<size_t>(m) * down_rows;
                f32* dst = hc_down_batch_.data() + static_cast<size_t>(m) * lr;
                std::memmove(dst, src, lr * sizeof(f32));
            }
        }
        st = run_hc_gemm(up_ref, hc_down_batch_.data(), hc_gate_batch_.data(), hc_dim, lr);
        if (!st.is_ok()) return st;

        auto accum_token = [&](u32 m) {
            const f32* xm = hc_xn_batch_.data() + static_cast<size_t>(m) * hc_dim;
            const f32* gm = hc_gate_batch_.data() + static_cast<size_t>(m) * hc_dim;
            f32* ym = layer_in_batch_.data() + static_cast<size_t>(m) * hs;
            std::fill(ym, ym + hs, 0.0f);
            for (u32 c = 0; c < hc; ++c) {
                avx2_accumulate_gated_stream(
                    xm + static_cast<size_t>(c) * hs, gm + static_cast<size_t>(c) * hs, ym, hs, inv_hc);
            }
        };
        if (batch_m >= 8u) {
            pool_->parallel_for(0, batch_m, [&](u64 m_idx) {
                accum_token(static_cast<u32>(m_idx));
            });
        } else {
            for (u32 m = 0; m < batch_m; ++m) {
                accum_token(m);
            }
        }
        if (prof_prefill) active_profile_.prefill_hc_ms += elapsed_ms(t_hc0);
        if (prof_decode_batch) active_profile_.verify_hc_ms += elapsed_ms(t_hc0);
        return Status::ok();
    };

    auto run_hc_combine_batch = [&](const std::vector<f32>& block_out_batch) {
        const auto t_hc0 = std::chrono::steady_clock::now();
        auto combine_token = [&](u32 m) {
            const f32* bm = block_out_batch.data() + static_cast<size_t>(m) * hs;
            const f32* im = inject_w_batch_.data() + static_cast<size_t>(m) * hc;
            f32* sm = streams_batch_.data() + static_cast<size_t>(m) * hc_dim;
            for (u32 c = 0; c < hc; ++c) {
                const f32 w = 2.0f / (1.0f + std::exp(-im[c] * inv_hc));
                avx2_fmadd_scaled(bm, sm + static_cast<size_t>(c) * hs, hs, w);
            }
        };
        if (batch_m >= 8u) {
            pool_->parallel_for(0, batch_m, [&](u64 m_idx) {
                combine_token(static_cast<u32>(m_idx));
            });
        } else {
            for (u32 m = 0; m < batch_m; ++m) {
                combine_token(m);
            }
        }
        if (prof_prefill) active_profile_.prefill_hc_ms += elapsed_ms(t_hc0);
        if (prof_decode_batch) active_profile_.verify_hc_ms += elapsed_ms(t_hc0);
    };

    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        const LayerTensorRefs& lr_ref = layer_refs_[l];

        if (qwen_cfg_.has_ple_layer(l)) {
            const auto t_ple0 = std::chrono::steady_clock::now();
            if (!save_mtp_checkpoints && batch_m > 1u && cfg_.ple_batch_size > 1u) {
                Status st = run_ple_layer_batch(l, token_ids, batch_m, streams_batch_.data());
                if (!st.is_ok()) return st;
            } else {
                for (u32 m = 0; m < batch_m; ++m) {
                    token_history_.push_back(token_ids[m]);
                    std::memcpy(streams_.data(), streams_batch_.data() + static_cast<size_t>(m) * hc_dim,
                                hc_dim * sizeof(f32));
                    Status st = run_ple_layer(l, streams_);
                    if (!st.is_ok()) return st;
                    std::memcpy(streams_batch_.data() + static_cast<size_t>(m) * hc_dim, streams_.data(),
                                hc_dim * sizeof(f32));
                    if (save_mtp_checkpoints && (m + 1u < batch_m)) {
                        capture_mtp_ple_ckpt(m);
                    }
                }
            }
            history_pushed = true;
            if (prof_prefill) active_profile_.prefill_ple_ms += elapsed_ms(t_ple0);
            if (prof_decode_batch) active_profile_.verify_ple_ms += elapsed_ms(t_ple0);
        }

        // Campaign 072: Fused HC_attn + GpuDeltaNet (+ combine + HC_ffn on decode) in ONE CUDA Graph
        // launch / sync / H2D / D2H for DeltaNet layers.
        bool fused_hc_dn_done = false;
        bool fused_hc_ffn_done = false;
#ifdef WININFER_ENABLE_CUDA
        if (!qwen_cfg_.is_full_attention_layer(l) && gpu_dn_ && gpu_dn_->is_ready() &&
            !dflash2_loaded_ &&
            ((save_mtp_checkpoints && batch_m >= 1u && batch_m <= cuda::GpuDeltaNet::kMaxBatchM) ||
             (!save_mtp_checkpoints && batch_m >= 16u && batch_m <= 1024u))) {
            static const bool fused_hc_dn_disabled = []() {
                const char* v = std::getenv("WININFER_DISABLE_FUSED_HC_DN");
                return v != nullptr && v[0] == '1';
            }();
            static const bool fused_hc_ffn_disabled = []() {
                const char* v = std::getenv("WININFER_DISABLE_FUSED_HC_FFN");
                return v != nullptr && v[0] == '1';
            }();
            static const bool dn_pf_gpu_disabled = []() {
                const char* v = std::getenv("WININFER_DISABLE_DELTANET_PREFILL_GPU");
                return v != nullptr && v[0] == '1';
            }();
            const u32 dn_idx_f = layer_to_dn_idx_[l];
            if (!fused_hc_dn_disabled && (save_mtp_checkpoints || !dn_pf_gpu_disabled) &&
                gpu_dn_->has_hc_attn(dn_idx_f) && gpu_dn_->has_beta_alpha(dn_idx_f)) {
                const auto t_fdn0 = std::chrono::steady_clock::now();
                if (!gpu_dn_states_synced_) {
                    for (u32 sl = 0; sl < qwen_cfg_.num_hidden_layers; ++sl) {
                        if (qwen_cfg_.is_full_attention_layer(sl)) continue;
                        const u32 sdn = layer_to_dn_idx_[sl];
                        gpu_dn_->upload_state(sdn,
                                              deltanet_states_[sl].recurrent_state.data(),
                                              deltanet_states_[sl].conv_buffer.data(),
                                              deltanet_states_[sl].conv_pos);
                    }
                    gpu_dn_states_synced_ = true;
                }
                if (save_mtp_checkpoints) {
                    if (!fused_hc_ffn_disabled && gpu_dn_->has_hc_ffn(dn_idx_f)) {
                        if (!gpu_dn_->forward_hc_attn_ffn_batch(dn_idx_f, batch_m,
                                                                streams_batch_.data(), streams_batch_.data(),
                                                                inject_w_batch_.data(), layer_in_batch_.data())) {
                            return Status::error(StatusCode::InvalidArgument, "GpuDeltaNet forward_hc_attn_ffn_batch failed");
                        }
                        gpu_ops_ += 5u * batch_m;
                        fused_hc_ffn_done = true;
                    } else {
                        if (!gpu_dn_->forward_hc_attn_batch(dn_idx_f, batch_m, streams_batch_.data(),
                                                            inject_w_batch_.data(), attn_out_batch_.data())) {
                            return Status::error(StatusCode::InvalidArgument, "GpuDeltaNet forward_hc_attn_batch failed");
                        }
                        gpu_ops_ += 3u * batch_m;
                    }
                    if (prof_decode_batch) active_profile_.verify_deltanet_ms += elapsed_ms(t_fdn0);
                } else {
                    static const bool fused_hc_ffn_pf_disabled = []() {
                        const char* v = std::getenv("WININFER_DISABLE_FUSED_HC_FFN_PREFILL");
                        return v != nullptr && v[0] == '1';
                    }();
                    bool pf_ffn_ok = false;
                    if (!fused_hc_ffn_pf_disabled && gpu_dn_->has_hc_ffn(dn_idx_f)) {
                        pf_ffn_ok = true;
                        for (u32 off = 0u; off < batch_m; off += cuda::GpuDeltaNet::kMaxPrefillM) {
                            const u32 sub = (std::min<u32>)(cuda::GpuDeltaNet::kMaxPrefillM, batch_m - off);
                            if (!gpu_dn_->forward_hc_attn_ffn_prefill_chunk(
                                    dn_idx_f, sub,
                                    streams_batch_.data() + static_cast<size_t>(off) * hc_dim,
                                    streams_batch_.data() + static_cast<size_t>(off) * hc_dim,
                                    inject_w_batch_.data() + static_cast<size_t>(off) * hc,
                                    layer_in_batch_.data() + static_cast<size_t>(off) * hs)) {
                                if (off == 0u) {
                                    pf_ffn_ok = false;
                                    break;
                                }
                                return Status::error(StatusCode::InvalidArgument, "GpuDeltaNet forward_hc_attn_ffn_prefill_chunk failed");
                            }
                        }
                    }
                    if (pf_ffn_ok) {
                        deltanet_states_[l].step_count += batch_m;
                        gpu_ops_ += 5u * batch_m;
                        fused_hc_ffn_done = true;
                        if (prof_prefill) active_profile_.prefill_deltanet_ms += elapsed_ms(t_fdn0);
                    } else {
                        for (u32 off = 0u; off < batch_m; off += cuda::GpuDeltaNet::kMaxPrefillM) {
                            const u32 sub = (std::min<u32>)(cuda::GpuDeltaNet::kMaxPrefillM, batch_m - off);
                            if (!gpu_dn_->forward_hc_attn_prefill_chunk(
                                    dn_idx_f, sub,
                                    streams_batch_.data() + static_cast<size_t>(off) * hc_dim,
                                    inject_w_batch_.data() + static_cast<size_t>(off) * hc,
                                    attn_out_batch_.data() + static_cast<size_t>(off) * hs)) {
                                return Status::error(StatusCode::InvalidArgument, "GpuDeltaNet forward_hc_attn_prefill_chunk failed");
                            }
                        }
                        deltanet_states_[l].step_count += batch_m;
                        gpu_ops_ += 3u * batch_m;
                        if (prof_prefill) active_profile_.prefill_deltanet_ms += elapsed_ms(t_fdn0);
                    }
                }
                fused_hc_dn_done = true;
            }
        }
#endif
        Status st = Status::ok();
        if (!fused_hc_dn_done) {
            st = run_hc_mix_batch(lr_ref.hc_attn_norm, lr_ref.hc_attn_norm_vram, lr_ref.hc_attn_down, lr_ref.hc_attn_up, true);
            if (!st.is_ok()) return st;
            if (dflash2_loaded_ && dflash2_capture_.tap_index(l) >= 0) {
                (void)dflash2_capture_.capture_layer(l, layer_in_batch_.data(), batch_m, hs);
            }
        }

        if (fused_hc_dn_done) {
            // attn_out_batch_ and inject_w_batch_ already computed on GPU.
        } else if (qwen_cfg_.is_full_attention_layer(l)) {
            const auto t_attn0 = std::chrono::steady_clock::now();
            const u32 n_heads = qwen_cfg_.num_attention_heads;
            const u32 n_kv = qwen_cfg_.num_key_value_heads;
            const u32 hdim = qwen_cfg_.head_dim;
            const u32 q_dim = n_heads * hdim;
            const u32 kv_dim = n_kv * hdim;
            const u32 idx_q_dim = qwen_cfg_.indexer_n_heads * qwen_cfg_.indexer_head_dim;
            const u32 idx_k_dim = qwen_cfg_.indexer_kv_heads * qwen_cfg_.indexer_head_dim;
            const bool has_idx = (idx_q_dim > 0 && idx_k_dim > 0 &&
                                  lr_ref.indexer_q.data != nullptr && lr_ref.indexer_k.data != nullptr);
            const bool need_idx_q = has_idx &&
                (qwen_cfg_.indexer_budget == 0u || start_pos + batch_m > qwen_cfg_.indexer_budget);

            if (lr_ref.attn_q.vram.ptr != nullptr && lr_ref.attn_k.vram.ptr != nullptr &&
                lr_ref.attn_v.vram.ptr != nullptr && cuda_ && cuda_->is_available()) {
                bool idx_overlapped = false;
                for (u32 off = 0u; off < batch_m; off += cuda::CudaBackend::kMaxBatchGemmM) {
                    const u32 sub = (std::min<u32>)(cuda::CudaBackend::kMaxBatchGemmM, batch_m - off);
                    if (!(st = cuda_->gemm_qkv_resident_batch_async(
                            lr_ref.attn_q.vram, lr_ref.attn_q.gpu_type_id(), q_dim * 2u,
                            lr_ref.attn_k.vram, lr_ref.attn_k.gpu_type_id(), kv_dim,
                            lr_ref.attn_v.vram, lr_ref.attn_v.gpu_type_id(), kv_dim,
                            layer_in_batch_.data() + static_cast<size_t>(off) * hs,
                            sub, hs)).is_ok()) return st;
                    // Overlap CPU indexer projections behind the first GPU Q/K/V launch.
                    if (!idx_overlapped) {
                        if (need_idx_q && lr_ref.indexer_q.vram.ptr == nullptr) {
                            if (!(st = cpu::gemm_quant_avx2_ex(
                                    *pool_, lr_ref.indexer_q.type_id, lr_ref.indexer_q.data,
                                    layer_in_batch_.data(), idx_q_batch_.data(),
                                    batch_m, idx_q_dim, hs, cfg_.gemm_config, nullptr)).is_ok()) {
                                (void)cuda_->gemm_qkv_resident_batch_finish(
                                    q_and_gate_batch_.data() + static_cast<size_t>(off) * q_dim * 2u, q_dim * 2u,
                                    k_batch_.data() + static_cast<size_t>(off) * kv_dim, kv_dim,
                                    v_batch_.data() + static_cast<size_t>(off) * kv_dim, kv_dim, sub);
                                return st;
                            }
                            cpu_ops_ += batch_m;
                        }
                        if (has_idx && lr_ref.indexer_k.vram.ptr == nullptr) {
                            if (!(st = cpu::gemm_quant_avx2_ex(
                                    *pool_, lr_ref.indexer_k.type_id, lr_ref.indexer_k.data,
                                    layer_in_batch_.data(), idx_k_batch_.data(),
                                    batch_m, idx_k_dim, hs, cfg_.gemm_config, nullptr)).is_ok()) {
                                (void)cuda_->gemm_qkv_resident_batch_finish(
                                    q_and_gate_batch_.data() + static_cast<size_t>(off) * q_dim * 2u, q_dim * 2u,
                                    k_batch_.data() + static_cast<size_t>(off) * kv_dim, kv_dim,
                                    v_batch_.data() + static_cast<size_t>(off) * kv_dim, kv_dim, sub);
                                return st;
                            }
                            cpu_ops_ += batch_m;
                        }
                        idx_overlapped = true;
                    }
                    if (!(st = cuda_->gemm_qkv_resident_batch_finish(
                            q_and_gate_batch_.data() + static_cast<size_t>(off) * q_dim * 2u, q_dim * 2u,
                            k_batch_.data() + static_cast<size_t>(off) * kv_dim, kv_dim,
                            v_batch_.data() + static_cast<size_t>(off) * kv_dim, kv_dim,
                            sub)).is_ok()) return st;
                }
                gpu_ops_ += 3ULL * batch_m;
                if (need_idx_q && lr_ref.indexer_q.vram.ptr != nullptr) {
                    if (!(st = gemm_tensor_ref(lr_ref.indexer_q, layer_in_batch_.data(), idx_q_batch_.data(), batch_m, idx_q_dim, hs)).is_ok()) return st;
                }
                if (has_idx && lr_ref.indexer_k.vram.ptr != nullptr) {
                    if (!(st = gemm_tensor_ref(lr_ref.indexer_k, layer_in_batch_.data(), idx_k_batch_.data(), batch_m, idx_k_dim, hs)).is_ok()) return st;
                }
            } else {
                if (!(st = gemm_tensor_ref(lr_ref.attn_q, layer_in_batch_.data(), q_and_gate_batch_.data(), batch_m, q_dim * 2, hs)).is_ok()) return st;
                if (!(st = gemm_tensor_ref(lr_ref.attn_k, layer_in_batch_.data(), k_batch_.data(), batch_m, kv_dim, hs)).is_ok()) return st;
                if (!(st = gemm_tensor_ref(lr_ref.attn_v, layer_in_batch_.data(), v_batch_.data(), batch_m, kv_dim, hs)).is_ok()) return st;
                if (need_idx_q) {
                    if (!(st = gemm_tensor_ref(lr_ref.indexer_q, layer_in_batch_.data(), idx_q_batch_.data(), batch_m, idx_q_dim, hs)).is_ok()) return st;
                }
                if (has_idx) {
                    if (!(st = gemm_tensor_ref(lr_ref.indexer_k, layer_in_batch_.data(), idx_k_batch_.data(), batch_m, idx_k_dim, hs)).is_ok()) return st;
                }
            }

            attention::QwenSparseAttnParams ap;
            ap.num_heads = n_heads;
            ap.num_kv_heads = n_kv;
            ap.head_dim = hdim;
            ap.rot_dim = qwen_cfg_.rot_dim();
            ap.rope_theta = qwen_cfg_.rope_theta;
            ap.rope_interleaved = qwen_cfg_.mrope_interleaved;
            ap.rms_norm_eps = qwen_cfg_.rms_norm_eps;
            ap.indexer_n_heads = qwen_cfg_.indexer_n_heads;
            ap.indexer_kv_heads = qwen_cfg_.indexer_kv_heads;
            ap.indexer_head_dim = qwen_cfg_.indexer_head_dim;
            ap.indexer_budget = qwen_cfg_.indexer_budget;
            ap.apply_qk_norm = true;
            ap.q_norm_weight = lr_ref.attn_q_norm;
            ap.k_norm_weight = lr_ref.attn_k_norm;

            if (cfg_.prefill_mode != PrefillMode::Sequential && batch_m > 1u) {
                st = attention::qwen_sparse_attention_batch(
                    *pool_,
                    kv_states_[l],
                    ap,
                    start_pos,
                    batch_m,
                    q_and_gate_batch_.data(),
                    k_batch_.data(),
                    v_batch_.data(),
                    need_idx_q ? idx_q_batch_.data() : nullptr,
                    has_idx ? idx_k_batch_.data() : nullptr,
                    attn_val_batch_.data(),
                    &cfg_.indexer_config,
                    cuda_.get());
                if (!st.is_ok()) return st;
            } else {
                for (u32 m = 0; m < batch_m; ++m) {
                    const f32* qgm = q_and_gate_batch_.data() + static_cast<size_t>(m) * q_dim * 2u;
                    for (u32 h = 0; h < n_heads; ++h) {
                        std::memcpy(q_buf_.data() + static_cast<size_t>(h) * hdim,
                                    qgm + static_cast<size_t>(h) * 2 * hdim, hdim * sizeof(f32));
                        std::memcpy(gate_buf_.data() + static_cast<size_t>(h) * hdim,
                                    qgm + (static_cast<size_t>(h) * 2 + 1) * hdim, hdim * sizeof(f32));
                    }
                    st = attention::qwen_sparse_attention_step(
                        kv_states_[l], ap, start_pos + m,
                        q_buf_.data(),
                        k_batch_.data() + static_cast<size_t>(m) * kv_dim,
                        v_batch_.data() + static_cast<size_t>(m) * kv_dim,
                        gate_buf_.data(),
                        has_idx ? (idx_q_batch_.data() + static_cast<size_t>(m) * idx_q_dim) : nullptr,
                        has_idx ? (idx_k_batch_.data() + static_cast<size_t>(m) * idx_k_dim) : nullptr,
                        attn_val_batch_.data() + static_cast<size_t>(m) * q_dim);
                    if (!st.is_ok()) return st;
                }
            }
            if (!(st = gemm_tensor_ref(lr_ref.attn_output, attn_val_batch_.data(), attn_out_batch_.data(), batch_m, hs, q_dim)).is_ok()) return st;
            if (prof_prefill) active_profile_.prefill_attn_ms += elapsed_ms(t_attn0);
            if (prof_decode_batch) active_profile_.verify_attn_ms += elapsed_ms(t_attn0);
        } else {
            const auto t_dn0 = std::chrono::steady_clock::now();
            const u32 key_dim = qwen_cfg_.linear_num_key_heads * qwen_cfg_.linear_key_head_dim;
            const u32 val_dim = qwen_cfg_.linear_num_value_heads * qwen_cfg_.linear_value_head_dim;
            const u32 conv_dim = 2u * key_dim + val_dim;

            const auto t_dp0 = prof_prefill ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            bool dn_ran_on_gpu = false;
#ifdef WININFER_ENABLE_CUDA
            if (gpu_dn_ && gpu_dn_->is_ready() && !save_mtp_checkpoints && !dflash2_loaded_ &&
                batch_m >= 1u && batch_m <= 1024u) {
                static const bool dn_pf_gpu_disabled = []() {
                    const char* v = std::getenv("WININFER_DISABLE_DELTANET_PREFILL_GPU");
                    return v != nullptr && v[0] == '1';
                }();
                if (!dn_pf_gpu_disabled) {
                    if (!gpu_dn_states_synced_) {
                        for (u32 sl = 0; sl < qwen_cfg_.num_hidden_layers; ++sl) {
                            if (qwen_cfg_.is_full_attention_layer(sl)) continue;
                            const u32 sdn = layer_to_dn_idx_[sl];
                            gpu_dn_->upload_state(sdn,
                                                  deltanet_states_[sl].recurrent_state.data(),
                                                  deltanet_states_[sl].conv_buffer.data(),
                                                  deltanet_states_[sl].conv_pos);
                        }
                        gpu_dn_states_synced_ = true;
                    }
                    const u32 dn_idx = layer_to_dn_idx_[l];
                    const bool need_cpu_ba = !gpu_dn_->has_beta_alpha(dn_idx);
                    if (need_cpu_ba) {
                        if (!(st = gemm_tensor_ref(lr_ref.ssm_beta_alpha, layer_in_batch_.data(), beta_alpha_batch_.data(),
                                                   batch_m, qwen_cfg_.linear_num_value_heads * 2u, hs)).is_ok()) return st;
                    }
                    for (u32 off = 0u; off < batch_m; off += cuda::GpuDeltaNet::kMaxPrefillM) {
                        const u32 sub = (std::min<u32>)(cuda::GpuDeltaNet::kMaxPrefillM, batch_m - off);
                        const f32* ba_ptr = need_cpu_ba
                            ? (beta_alpha_batch_.data() + static_cast<size_t>(off) * qwen_cfg_.linear_num_value_heads * 2u)
                            : nullptr;
                        if (!gpu_dn_->forward_prefill_chunk(
                                dn_idx, sub,
                                layer_in_batch_.data() + static_cast<size_t>(off) * hs,
                                ba_ptr,
                                attn_out_batch_.data() + static_cast<size_t>(off) * hs)) {
                            return Status::error(StatusCode::InvalidArgument, "GpuDeltaNet forward_prefill_chunk failed");
                        }
                    }
                    deltanet_states_[l].step_count += batch_m;
                    gpu_ops_ += batch_m;
                    if (prof_prefill) active_profile_.prefill_deltanet_ms += elapsed_ms(t_dn0);
                    dn_ran_on_gpu = true;
                }
            }
            if (!dn_ran_on_gpu && gpu_dn_ && gpu_dn_->is_ready() && save_mtp_checkpoints &&
                batch_m >= 1u && batch_m <= cuda::GpuDeltaNet::kMaxBatchM) {
                if (!gpu_dn_states_synced_) {
                    for (u32 sl = 0; sl < qwen_cfg_.num_hidden_layers; ++sl) {
                        if (qwen_cfg_.is_full_attention_layer(sl)) continue;
                        const u32 sdn = layer_to_dn_idx_[sl];
                        gpu_dn_->upload_state(sdn,
                                              deltanet_states_[sl].recurrent_state.data(),
                                              deltanet_states_[sl].conv_buffer.data(),
                                              deltanet_states_[sl].conv_pos);
                    }
                    gpu_dn_states_synced_ = true;
                }
                const u32 dn_idx = layer_to_dn_idx_[l];
                const f32* ba_ptr = nullptr;
                if (!gpu_dn_->has_beta_alpha(dn_idx)) {
                    if (!(st = gemm_tensor_ref(lr_ref.ssm_beta_alpha, layer_in_batch_.data(), beta_alpha_batch_.data(),
                                               batch_m, qwen_cfg_.linear_num_value_heads * 2u, hs)).is_ok()) return st;
                    ba_ptr = beta_alpha_batch_.data();
                }
                if (!gpu_dn_->forward_batch(dn_idx, batch_m, layer_in_batch_.data(),
                                            ba_ptr, attn_out_batch_.data())) {
                    return Status::error(StatusCode::InvalidArgument, "GpuDeltaNet forward_batch failed");
                }
                if (prof_prefill) active_profile_.prefill_deltanet_ms += elapsed_ms(t_dn0);
                if (prof_decode_batch) active_profile_.verify_deltanet_ms += elapsed_ms(t_dn0);
                dn_ran_on_gpu = true;
            }
#endif
            if (!dn_ran_on_gpu) {
            bool proj_on_gpu = false;
#ifdef WININFER_ENABLE_CUDA
            const u32 dn_idx_pf = layer_to_dn_idx_[l];
            if (batch_m > 4u && gpu_dn_ && gpu_dn_->is_ready() && cuda_ && cuda_->is_available() &&
                gpu_dn_->qkv_gate_ptr(dn_idx_pf) != nullptr &&
                gpu_dn_->ssm_out_ptr(dn_idx_pf) != nullptr) {
                cuda::VramAllocation qg_vram{gpu_dn_->qkv_gate_ptr(dn_idx_pf), gpu_dn_->qkv_gate_bytes(dn_idx_pf)};
                Status gst = cuda_->gemm_resident_batch_sync(
                    qg_vram, 8u, layer_in_batch_.data(), qkv_gate_batch_.data(),
                    batch_m, conv_dim + val_dim, hs);
                if (gst.is_ok()) {
                    gpu_ops_ += batch_m;
                    proj_on_gpu = true;
                }
            }
#endif
            if (!proj_on_gpu) {
                if (!(st = gemm_tensor_ref(lr_ref.attn_qkv_gate, layer_in_batch_.data(), qkv_gate_batch_.data(), batch_m, conv_dim + val_dim, hs)).is_ok()) return st;
            }
            if (!(st = gemm_tensor_ref(lr_ref.ssm_beta_alpha, layer_in_batch_.data(), beta_alpha_batch_.data(), batch_m, qwen_cfg_.linear_num_value_heads * 2u, hs)).is_ok()) return st;
            if (prof_prefill) active_profile_.prefill_deltanet_proj_ms += elapsed_ms(t_dp0);

            recurrent::DeltaNetParams dp;
            dp.num_key_heads = qwen_cfg_.linear_num_key_heads;
            dp.num_value_heads = qwen_cfg_.linear_num_value_heads;
            dp.key_head_dim = qwen_cfg_.linear_key_head_dim;
            dp.value_head_dim = qwen_cfg_.linear_value_head_dim;
            dp.conv_kernel_dim = qwen_cfg_.linear_conv_kernel_dim;
            dp.rms_norm_eps = qwen_cfg_.rms_norm_eps;
            dp.conv1d_weight = lr_ref.ssm_conv1d;
            dp.a_log = lr_ref.ssm_a;
            dp.dt_bias = lr_ref.ssm_dt_bias;
            dp.norm_weight = lr_ref.ssm_norm;
            dp.a_is_precomputed_neg_exp = true;
            dp.gate_is_sigmoid = true;

            static const bool dn_mtp_batch_disabled = []() {
                const char* v = std::getenv("WININFER_DISABLE_DELTANET_MTP_BATCH");
                return v != nullptr && v[0] == '1';
            }();
            if (cfg_.prefill_mode != PrefillMode::Sequential && batch_m > 1u &&
                (!save_mtp_checkpoints || !dn_mtp_batch_disabled)) {
                recurrent::DeltaNetBatchStats dn_stats{};
                const bool collect_dn_stats = cfg_.enable_profile || cfg_.prefill_stats || cfg_.deltanet_stats;
                std::vector<recurrent::DeltaNetCheckpointSink> ckpt_sinks;
                if (save_mtp_checkpoints && batch_m > 1u) {
                    const u32 dn_idx = layer_to_dn_idx_[l];
                    ckpt_sinks.resize(batch_m - 1u);
                    for (u32 m = 0; m + 1u < batch_m; ++m) {
                        auto& ck = mtp_dn_ckpts_[m][dn_idx];
                        ckpt_sinks[m].conv_buf = ck.conv_buf.data();
                        ckpt_sinks[m].state = ck.state.data();
                        ckpt_sinks[m].conv_pos = &ck.conv_pos;
                        ckpt_sinks[m].step_count = &ck.step_count;
                    }
                }
                st = recurrent::deltanet_batch_mt(
                    *pool_,
                    dp,
                    deltanet_states_[l],
                    qkv_gate_batch_.data(),
                    beta_alpha_batch_.data(),
                    batch_m,
                    ssm_val_batch_.data(),
                    cfg_.deltanet_backend,
                    cfg_.deltanet_chunk_size,
                    collect_dn_stats ? &dn_stats : nullptr,
                    ckpt_sinks.empty() ? nullptr : ckpt_sinks.data());
                if (!st.is_ok()) return st;
                if (collect_dn_stats) {
                    active_profile_.dn_conv_norm_ms += dn_stats.conv_norm_ms;
                    active_profile_.dn_recurrence_ms += dn_stats.recurrence_ms;
                    active_profile_.dn_chunk_size = dn_stats.effective_chunk_size;
                }
            } else {
                for (u32 m = 0; m < batch_m; ++m) {
                    const f32* qkvm = qkv_gate_batch_.data() + static_cast<size_t>(m) * (conv_dim + val_dim);
                    const f32* bam  = beta_alpha_batch_.data() + static_cast<size_t>(m) * qwen_cfg_.linear_num_value_heads * 2u;
                    st = recurrent::deltanet_step_mt(
                        *pool_,
                        deltanet_states_[l], dp,
                        qkvm,
                        bam + qwen_cfg_.linear_num_value_heads,
                        bam,
                        qkvm + conv_dim,
                        ssm_val_batch_.data() + static_cast<size_t>(m) * val_dim);
                    if (!st.is_ok()) return st;
                    if (save_mtp_checkpoints && (m + 1u < batch_m)) {
                        capture_mtp_deltanet_ckpt(m, layer_to_dn_idx_[l], deltanet_states_[l]);
                    }
                }
            }
            const auto t_dp1 = prof_prefill ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            bool ssm_out_on_gpu = false;
#ifdef WININFER_ENABLE_CUDA
            if (proj_on_gpu && gpu_dn_ && gpu_dn_->is_ready() && cuda_ && cuda_->is_available()) {
                cuda::VramAllocation so_vram{gpu_dn_->ssm_out_ptr(dn_idx_pf), gpu_dn_->ssm_out_bytes(dn_idx_pf)};
                Status gst = cuda_->gemm_resident_batch_sync(
                    so_vram, 8u, ssm_val_batch_.data(), attn_out_batch_.data(),
                    batch_m, hs, val_dim);
                if (gst.is_ok()) {
                    gpu_ops_ += batch_m;
                    ssm_out_on_gpu = true;
                }
            }
#endif
            if (!ssm_out_on_gpu) {
                if (!(st = gemm_tensor_ref(lr_ref.ssm_out, ssm_val_batch_.data(), attn_out_batch_.data(), batch_m, hs, val_dim)).is_ok()) return st;
            }
            if (prof_prefill) active_profile_.prefill_deltanet_proj_ms += elapsed_ms(t_dp1);
            if (prof_prefill) active_profile_.prefill_deltanet_ms += elapsed_ms(t_dn0);
            if (prof_decode_batch) active_profile_.verify_deltanet_ms += elapsed_ms(t_dn0);
            }
        }

        if (!fused_hc_ffn_done) {
            run_hc_combine_batch(attn_out_batch_);

            st = run_hc_mix_batch(lr_ref.hc_ffn_norm, lr_ref.hc_ffn_norm_vram, lr_ref.hc_ffn_down, lr_ref.hc_ffn_up, true);
            if (!st.is_ok()) return st;
        }

        const auto t_moe0 = std::chrono::steady_clock::now();
        moe_ws_.layer_idx = l;
        moe_ws_.profile_timing = false;
        moe_ws_.batch_stats = {};
        st = moe::run_moe_layer_batch(
            *pool_, lr_ref.moe,
            layer_in_batch_.data(),
            moe_out_batch_.data(),
            batch_m,
            moe_ws_);
        if (!st.is_ok()) return st;
        if (cfg_.enable_profile || cfg_.prefill_stats || cfg_.moe_stats) {
            active_profile_.moe_grouping_ms += moe_ws_.batch_stats.grouping_ms;
            active_profile_.moe_routed_gemm_ms += moe_ws_.batch_stats.routed_gemm_ms;
            active_profile_.moe_shared_ms += moe_ws_.batch_stats.shared_ms;
            active_profile_.moe_unique_experts += moe_ws_.batch_stats.unique_experts;
            active_profile_.moe_total_assignments += moe_ws_.batch_stats.total_assignments;
            active_profile_.moe_barriers += moe_ws_.batch_stats.barriers;
        }
        if (prof_prefill) active_profile_.prefill_moe_ms += elapsed_ms(t_moe0);
        if (prof_decode_batch) {
            active_profile_.verify_moe_ms += elapsed_ms(t_moe0);
            active_profile_.verify_moe_grouping_ms += moe_ws_.batch_stats.grouping_ms;
            active_profile_.verify_moe_routed_ms += moe_ws_.batch_stats.routed_gemm_ms;
        }
        cpu_ops_ += 26ULL * batch_m;

        run_hc_combine_batch(moe_out_batch_);
    }

    if (!history_pushed) {
        for (u32 m = 0; m < batch_m; ++m) {
            token_history_.push_back(token_ids[m]);
        }
    }

    // Preserve last token's trunk streams in streams_ for optional MTP continuity
    std::memcpy(streams_.data(), streams_batch_.data() + static_cast<size_t>(batch_m - 1u) * hc_dim,
                hc_dim * sizeof(f32));

    if (out_all_logits != nullptr) {
        Status st = run_hc_mix_batch(output_hc_norm_ptr_, output_hc_norm_vram_, output_hc_down_ref_, output_hc_up_ref_, false);
        if (!st.is_ok()) return st;
        const auto t_lm0 = std::chrono::steady_clock::now();
        st = gemm_tensor_ref(output_weight_ref_, layer_in_batch_.data(), out_all_logits, batch_m, qwen_cfg_.vocab_size, hs);
        if (!st.is_ok()) return st;
        if (prof_prefill) active_profile_.prefill_lm_head_ms += elapsed_ms(t_lm0);
        if (prof_decode_batch) active_profile_.verify_lm_head_ms += elapsed_ms(t_lm0);
        std::memcpy(logits_.data(), out_all_logits + static_cast<size_t>(batch_m - 1u) * qwen_cfg_.vocab_size,
                    qwen_cfg_.vocab_size * sizeof(f32));
    } else if (compute_last_logits) {
        const auto t_ohc0 = std::chrono::steady_clock::now();
        Status st = run_hyper_conn_mix_ref(
            output_hc_norm_ptr_, output_hc_down_ref_, output_hc_up_ref_, false,
            streams_, layer_in_, inject_w_buf_);
        if (!st.is_ok()) return st;
        if (prof_prefill) active_profile_.prefill_hc_ms += elapsed_ms(t_ohc0);
        if (prof_decode_batch) active_profile_.verify_hc_ms += elapsed_ms(t_ohc0);
        const auto t_lm0 = std::chrono::steady_clock::now();
        st = gemv_tensor_ref(output_weight_ref_, layer_in_.data(), logits_.data(), qwen_cfg_.vocab_size, hs);
        if (!st.is_ok()) return st;
        if (prof_prefill) active_profile_.prefill_lm_head_ms += elapsed_ms(t_lm0);
        if (prof_decode_batch) active_profile_.verify_lm_head_ms += elapsed_ms(t_lm0);
    }
    return Status::ok();
}

Result<std::string> Qwen4Engine::generate(
    const std::string& prompt,
    u32 max_new_tokens,
    const sampler::SamplerConfig& sampling,
    GenerationStats& out_stats,
    const std::function<void(const std::string&)>& on_token,
    const std::string& session_key,
    const std::function<void(u32 prompt_tokens, u32 reused_tokens, u32 prefill_tokens)>& on_started,
    const std::function<void(u32 done, u32 total)>& on_prefill_progress,
    const std::function<bool()>& should_cancel,
    bool prefill_only) {

    out_stats = GenerationStats{};

    const std::string formatted = cfg_.raw_prompt ? prompt : tokenizer_.format_chatml({{"user", prompt}}, true);
    std::vector<u32> prompt_ids = tokenizer_.encode(formatted, false);
    if (prompt_ids.empty()) {
        prompt_ids.push_back(tokenizer_.bos_token_id());
    }
    out_stats.prompt_tokens = static_cast<u32>(prompt_ids.size());

    if (prompt_ids.size() >= static_cast<size_t>(cfg_.max_seq_len)) {
        return Status::error(StatusCode::InvalidArgument,
            "Prompt length " + std::to_string(prompt_ids.size()) +
            " tokens exceeds max_seq_len " + std::to_string(cfg_.max_seq_len));
    }
    const bool unlimited = (!prefill_only && max_new_tokens == 0u);
    const u32 available_new = cfg_.max_seq_len - static_cast<u32>(prompt_ids.size());
    if (unlimited) {
        max_new_tokens = available_new;
    } else if (max_new_tokens > available_new) {
        max_new_tokens = available_new;
        out_stats.truncated_by_context = true;
    }

    const bool track_mtp_prefill = mtp_loaded_ && (sampling.temperature <= 0.0f) && (prompt_ids.size() > 1u);
    const bool prefix_cache_allowed = !session_key.empty() && !dflash2_loaded_ &&
        !kv_hierarchy_.is_initialized();
    u32 reused_tokens = 0;
    const PrefixCheckpoint* resume = prefix_cache_allowed
        ? find_prefix_checkpoint(session_key, prompt_ids, track_mtp_prefill)
        : nullptr;
    if (resume != nullptr) {
        reused_tokens = resume->boundary;
        restore_prefix_checkpoint(*resume);
        // Later checkpoints describe rows this prompt is about to overwrite.
        auto& list = prefix_cache_.checkpoints;
        while (!list.empty() && list.back().boundary > reused_tokens) {
            list.pop_back();
        }
        prefix_cache_.prompt_ids = prompt_ids;
    } else {
        reset_state();
        if (prefix_cache_allowed) {
            prefix_cache_.session_key = session_key;
            prefix_cache_.prompt_ids = prompt_ids;
            prefix_cache_.mtp_valid = track_mtp_prefill;
        }
    }
    const std::vector<f32> restored_prefix_streams = (reused_tokens > 0) ? streams_ : std::vector<f32>{};
    out_stats.reused_tokens = reused_tokens;
    out_stats.prefill_tokens = static_cast<u32>(prompt_ids.size()) - reused_tokens;
    if (on_started) on_started(out_stats.prompt_tokens, out_stats.reused_tokens, out_stats.prefill_tokens);
    if (should_cancel && should_cancel()) {
        out_stats.cancelled = true;
        out_stats.finish_reason = "cancelled";
        return std::string();
    }

    std::vector<u32> checkpoint_plan;
    if (prefix_cache_allowed) {
        if (!im_start_resolved_) {
            auto found = tokenizer_.find_token_id("<|im_start|>");
            im_start_found_ = found.has_value();
            im_start_token_id_ = found ? *found : 0u;
            im_start_resolved_ = true;
        }
        checkpoint_plan = plan_prefix_checkpoints(prompt_ids, reused_tokens);
    }

    // Prefill (batched multi-token GEMM across chunks of prefill_batch_size)
    const auto t_prefill0 = std::chrono::steady_clock::now();
    const u32 hc_dim = qwen_cfg_.hc_count * qwen_cfg_.hidden_size;
    if (track_mtp_prefill) {
        mtp_prefill_h_hist_.resize(prompt_ids.size() * hc_dim);
        if (reused_tokens > 0 && restored_prefix_streams.size() == hc_dim) {
            std::memcpy(mtp_prefill_h_hist_.data() + static_cast<size_t>(reused_tokens - 1u) * hc_dim,
                        restored_prefix_streams.data(), hc_dim * sizeof(f32));
        }
    }

    u32 chunk_cap = (std::max<u32>)(1u, cfg_.prefill_batch_size);
    if (cfg_.prefill_mode == PrefillMode::Sequential) {
        chunk_cap = 1u;
    } else if (cfg_.prefill_mode == PrefillMode::Auto &&
               !cfg_.prefill_batch_explicit &&
               cfg_.prefill_batch_size == 8u &&
               !dflash2_loaded_) {
        static const u32 kEnvChunkCap = []() {
            const char* v = std::getenv("WININFER_PREFILL_CHUNK_C071");
            if (v == nullptr) return 0u;
            const int c = std::atoi(v);
            return (c >= 16 && c <= 1024) ? static_cast<u32>(c) : 0u;
        }();
        if (kEnvChunkCap > 0u) {
            chunk_cap = (std::min<u32>)(kEnvChunkCap, static_cast<u32>(prompt_ids.size()));
        } else if (prompt_ids.size() >= 256u) {
            chunk_cap = 256u;
        } else if (prompt_ids.size() >= 128u) {
            chunk_cap = 128u;
        } else if (prompt_ids.size() >= 64u) {
            chunk_cap = 64u;
        } else if (prompt_ids.size() >= 24u) {
            chunk_cap = 32u;
        }
    } else if (cfg_.prefill_mode == PrefillMode::Auto &&
               !cfg_.prefill_batch_explicit &&
               cfg_.prefill_batch_size == 8u &&
               prompt_ids.size() >= 64u) {
        chunk_cap = 16u;
    }

    struct PrefillPoolGuard {
        std::unique_ptr<cpu::ThreadPool>& active;
        std::unique_ptr<cpu::ThreadPool>& prefill;
        bool swapped = false;
        PrefillPoolGuard(std::unique_ptr<cpu::ThreadPool>& a, std::unique_ptr<cpu::ThreadPool>& p)
            : active(a), prefill(p) {
            if (prefill) {
                std::swap(active, prefill);
                swapped = true;
            }
        }
        ~PrefillPoolGuard() {
            if (swapped) {
                std::swap(active, prefill);
            }
        }
        PrefillPoolGuard(const PrefillPoolGuard&) = delete;
        PrefillPoolGuard& operator=(const PrefillPoolGuard&) = delete;
    };

    if (dflash2_loaded_) {
        dflash2_capture_.reset();
        dflash2_engine_.reset_kv();
    }

    std::vector<PrefixCheckpoint> pending_checkpoints;
    size_t next_checkpoint = 0;
    auto maybe_capture_checkpoint = [&](u32 pos_now) {
        if (next_checkpoint < checkpoint_plan.size() && pos_now == checkpoint_plan[next_checkpoint]) {
            PrefixCheckpoint checkpoint;
            if (capture_prefix_checkpoint(checkpoint, pos_now)) {
                pending_checkpoints.push_back(std::move(checkpoint));
            }
            ++next_checkpoint;
        }
    };
    const u32 progress_total = out_stats.prefill_tokens;
    u32 progress_last_reported = 0;
    auto report_prefill_progress = [&](u32 done) {
        if (!on_prefill_progress || progress_total == 0) return;
        if (done > progress_total) done = progress_total;
        if (done != progress_total && done - progress_last_reported < 16u) return;
        if (done == progress_last_reported) return;
        progress_last_reported = done;
        on_prefill_progress(done, progress_total);
    };

    bool cancelled_prefill = false;
    {
        PrefillPoolGuard pool_guard(pool_, prefill_pool_);
        if (chunk_cap > 1u && (prompt_ids.size() - reused_tokens) > 1u) {
            size_t idx = reused_tokens;
            while (idx < prompt_ids.size()) {
                if (should_cancel && should_cancel()) {
                    cancelled_prefill = true;
                    break;
                }
                u32 chunk = static_cast<u32>((std::min<size_t>)(chunk_cap, prompt_ids.size() - idx));
                // End the chunk on the next checkpoint so its state can be captured there.
                if (next_checkpoint < checkpoint_plan.size() && idx + chunk > checkpoint_plan[next_checkpoint]) {
                    chunk = checkpoint_plan[next_checkpoint] - static_cast<u32>(idx);
                }
                const u32 start_pos = static_cast<u32>(idx);
                const bool is_last_chunk = (idx + chunk == prompt_ids.size());
                if (dflash2_loaded_) {
                    dflash2_capture_.reset();
                }
                Status st = forward_tokens_batch(prompt_ids.data() + idx, chunk, start_pos, is_last_chunk, nullptr, false);
                if (!st.is_ok()) return st;
                if (dflash2_loaded_ && cfg_.dflash2_speculative && dflash2_capture_.is_complete()) {
                    Status dst = dflash2_engine_.append_context_kv(dflash2_capture_.data(), chunk, start_pos);
                    if (!dst.is_ok()) return dst;
                }
                if (track_mtp_prefill) {
                    // A one-token chunk runs through forward_token, which leaves its state in
                    // streams_ (streams_batch_ may not even be allocated yet).
                    std::memcpy(mtp_prefill_h_hist_.data() + idx * hc_dim,
                                chunk == 1u ? streams_.data() : streams_batch_.data(),
                                static_cast<size_t>(chunk) * hc_dim * sizeof(f32));
                }
                idx += chunk;
                maybe_capture_checkpoint(static_cast<u32>(idx));
                report_prefill_progress(static_cast<u32>(idx) - reused_tokens);
            }
        } else {
            for (size_t i = reused_tokens; i < prompt_ids.size(); ++i) {
                if (should_cancel && should_cancel()) {
                    cancelled_prefill = true;
                    break;
                }
                const bool need_logits = (i + 1 == prompt_ids.size());
                if (dflash2_loaded_) {
                    dflash2_capture_.reset();
                }
                Status st = forward_token(prompt_ids[i], static_cast<u32>(i), need_logits);
                if (!st.is_ok()) return st;
                if (dflash2_loaded_ && cfg_.dflash2_speculative && dflash2_capture_.is_complete()) {
                    Status dst = dflash2_engine_.append_context_kv(dflash2_capture_.data(), 1u, static_cast<u32>(i));
                    if (!dst.is_ok()) return dst;
                }
                if (track_mtp_prefill) {
                    std::memcpy(mtp_prefill_h_hist_.data() + i * hc_dim, streams_.data(), hc_dim * sizeof(f32));
                }
                maybe_capture_checkpoint(static_cast<u32>(i) + 1u);
                report_prefill_progress(static_cast<u32>(i) + 1u - reused_tokens);
            }
        }
        if (!cancelled_prefill && track_mtp_prefill) {
            const size_t mtp_start = (reused_tokens > 0) ? static_cast<size_t>(reused_tokens) : 1u;
            if (mtp_start < prompt_ids.size()) {
                const u32 mtp_count = static_cast<u32>(prompt_ids.size() - mtp_start);
                const auto t_mtp_pf0 = std::chrono::steady_clock::now();
                if (cfg_.prefill_mode != PrefillMode::Sequential && mtp_count > 1u) {
                    Status st = prefill_mtp_kv_batch(
                        prompt_ids.data() + mtp_start,
                        mtp_prefill_h_hist_.data() + (mtp_start - 1u) * hc_dim,
                        mtp_count,
                        static_cast<u32>(mtp_start));
                    if (!st.is_ok()) return st;
                } else {
                    for (size_t i = mtp_start; i < prompt_ids.size(); ++i) {
                        if (should_cancel && should_cancel()) {
                            cancelled_prefill = true;
                            break;
                        }
                        Status st = step_mtp_draft(
                            prompt_ids[i],
                            static_cast<u32>(i),
                            mtp_prefill_h_hist_.data() + (i - 1u) * hc_dim,
                            nullptr,
                            nullptr,
                            false);
                        if (!st.is_ok()) return st;
                    }
                }
                if (cfg_.enable_profile || cfg_.prefill_stats) {
                    diag::Logger::instance().log(diag::LogLevel::Info, "MTP",
                        "prefill_mtp_kv_batch(" + std::to_string(mtp_count) + "): " +
                        std::to_string(elapsed_ms(t_mtp_pf0)) + " ms");
                }
            }
        }
    }
    if (cancelled_prefill) {
        out_stats.cancelled = true;
        out_stats.finish_reason = "cancelled";
        out_stats.prefill_ms = elapsed_ms(t_prefill0);
        out_stats.ttft_ms = out_stats.prefill_ms;
        return std::string();
    }
    out_stats.prefill_ms = elapsed_ms(t_prefill0);
    active_profile_.prefill_total_ms = out_stats.prefill_ms;
    active_profile_.prefill_tokens = static_cast<u64>(out_stats.prefill_tokens);
    out_stats.ttft_ms = out_stats.prefill_ms;
    out_stats.prefill_tok_per_s = out_stats.prefill_ms > 0.0
        ? (static_cast<f64>(out_stats.prefill_tokens) * 1000.0 / out_stats.prefill_ms)
        : 0.0;

    if (prefix_cache_allowed) {
        commit_prefix_checkpoints(std::move(pending_checkpoints));
    }

    if (prefill_only || max_new_tokens == 0) {
        out_stats.generated_tokens = 0;
        out_stats.finish_reason = prefill_only ? "stop" : "length";
        return std::string();
    }

    u32 pos = static_cast<u32>(prompt_ids.size());
    profiling_decode_phase_ = true;
    sampler::Sampler samp(sampling);
    std::vector<u32> generated_ids;
    std::vector<f64> itl_ms;
    std::string output_text;

    const auto t_dec0 = std::chrono::steady_clock::now();
    PROCESS_MEMORY_COUNTERS pmc0{};
    IO_COUNTERS ioc0{};
    u64 ple_bytes0 = 0;
    if (cfg_.enable_memory_stats) {
        GetProcessMemoryInfo(GetCurrentProcess(), &pmc0, sizeof(pmc0));
        GetProcessIoCounters(GetCurrentProcess(), &ioc0);
        if (cuda_ && cuda_->is_available()) cuda_->reset_pcie_counters();
        if (ple_pager_) ple_bytes0 = ple_pager_->stats().bytes_paged_in;
    }
    const bool use_mtp = mtp_loaded_ && (sampling.temperature <= 0.0f) && (cfg_.mtp_draft_steps > 0);
    const bool use_dflash2_spec = dflash2_loaded_ && cfg_.dflash2_speculative && !use_mtp && (sampling.temperature <= 0.0f);
    if (dflash2_loaded_) {
        out_stats.dflash2_enabled = true;
        out_stats.dflash2_speculative_active = use_dflash2_spec;
        out_stats.dflash2_load_ms = dflash2_engine_.last_stats().load_ms;
        out_stats.dflash2_width_cfg = cfg_.dflash2_draft_width;
        if (!use_dflash2_spec) {
            dflash2_capture_.reset();
            dflash2_engine_.reset_kv();
        }
    }
    if (use_dflash2_spec) {
        // Campaign 023: Live transactional DFlash2 speculative verify/commit/rollback loop.
        // Uses genuine 40-layer Qwen4 target verification + full DeltaNet/KV/PLE checkpoint rollback.
        mtp::MtpVerifier verifier(sampling.seed);
        const u32 vocab = qwen_cfg_.vocab_size;
        const auto& dcfg = dflash2_engine_.config();
        const u32 max_draft_w = dcfg.block_size - 1u;  // 7 drafts + 1 anchor = 8-token verify batch
        const u32 top_k = dcfg.selector_top_k;
        allocate_mtp_checkpoints(dcfg.block_size);
        dflash2_verify_logits_.resize(static_cast<size_t>(dcfg.block_size) * vocab);

        std::vector<u32> draft_tokens;
        std::vector<u32> batch_tokens;
        std::vector<u32> cand_ids(static_cast<size_t>(max_draft_w) * top_k, 0u);
        std::vector<f32> unary_logits(static_cast<size_t>(max_draft_w) * top_k, 0.0f);
        std::vector<f32> step_gate(static_cast<size_t>(max_draft_w) * dcfg.selector_rank, 0.0f);
        std::vector<u32> sel_path(max_draft_w, 0u);

        auto emit_tok = [&](u32 id) -> bool {
            if (id == tokenizer_.eos_token_id() || generated_ids.size() >= max_new_tokens) {
                return false;
            }
            generated_ids.push_back(id);
            const std::string piece = tokenizer_.decode({id}, false);
            output_text += piece;
            if (on_token) on_token(piece);
            return true;
        };

        const bool adaptive_width = (cfg_.dflash2_draft_width == 0u);
        const u32 fixed_width = adaptive_width ? 2u : (std::min<u32>)(max_draft_w, (std::max<u32>)(1u, cfg_.dflash2_draft_width));
        f64 df_ema_accept = 0.50;
        u32 df_cur_width = fixed_width;

        u32 cur_tok = samp.sample(logits_.data(), vocab, generated_ids);
        while (generated_ids.size() < max_new_tokens && cur_tok != tokenizer_.eos_token_id()) {
            if (should_cancel && should_cancel()) {
                out_stats.cancelled = true;
                break;
            }
            const auto t_cyc0 = std::chrono::steady_clock::now();
            const u32 rem_tokens = max_new_tokens - static_cast<u32>(generated_ids.size());
            const u32 req_w = adaptive_width ? df_cur_width : fixed_width;
            const u32 can_draft = (rem_tokens > 1u && pos + req_w + 1u < cfg_.max_seq_len)
                ? (std::min<u32>)(req_w, rem_tokens - 1u)
                : 0u;

            if (can_draft == 0u || !dflash2_capture_.is_complete()) {
                if (!emit_tok(cur_tok)) break;
                if (generated_ids.size() < max_new_tokens) {
                    dflash2_capture_.reset();
                    Status st = forward_token(cur_tok, pos++);
                    if (!st.is_ok()) return st;
                    cur_tok = samp.sample(logits_.data(), vocab, generated_ids);
                }
                itl_ms.push_back(elapsed_ms(t_cyc0));
                continue;
            }

            // 1. Campaign 024: Full masked-input [cur_tok, MASK(248077)...] draft forward + shared target lm_head
            out_stats.dflash2_hc_capture_complete = true;
            const auto t_d0 = std::chrono::steady_clock::now();
            const u32 block_m = 1u + can_draft;
            const u32 dhs = dcfg.hidden_size;
            dflash2_embeds_ws_.resize(static_cast<size_t>(block_m) * dhs);
            // Slot 0 = anchor token embedding; slots 1..can_draft = <|MASK|> (248077) embedding.
            for (u32 m = 0; m < block_m; ++m) {
                const u32 tid = (m == 0u) ? cur_tok : dcfg.mask_token_id;
                const u8* row_ptr = token_embd_ref_.data + static_cast<u64>(tid) * token_embd_row_bytes_;
                Status est = dequantize_row_to_f32(
                    token_embd_ref_.info->type, row_ptr,
                    dflash2_embeds_ws_.data() + static_cast<size_t>(m) * dhs, dhs);
                if (!est.is_ok()) return est;
            }
            // Pass nullptr for hc_features when full committed context KV is already populated!
            Status dst = dflash2_engine_.forward_block(
                (dflash2_engine_.committed_ctx_len() > 0u) ? nullptr : dflash2_capture_.data(),
                block_m, pos,
                dflash2_hidden_ws_.data(), dflash2_gate_ws_.data(),
                cpu::GemmConfig{}, dflash2_embeds_ws_.data());
            if (!dst.is_ok()) return dst;
            out_stats.dflash2_draft_ms += elapsed_ms(t_d0);

            // Project ALL `can_draft` draft hidden states (slots 1..can_draft) through target shared lm_head!
            const auto t_lm0 = std::chrono::steady_clock::now();
            dflash2_draft_logits_.resize(static_cast<size_t>(can_draft) * vocab);
            Status lst = gemm_tensor_ref(
                output_weight_ref_,
                dflash2_hidden_ws_.data() + static_cast<size_t>(dhs),
                dflash2_draft_logits_.data(),
                can_draft, vocab, dhs);
            if (!lst.is_ok()) return lst;
            out_stats.dflash2_lm_head_ms += elapsed_ms(t_lm0);

            // Select top-k candidates per draft position (NO anchor-logit reuse!) and run greedy walk.
            for (u32 p = 0; p < can_draft; ++p) {
                dflash2::select_top_k_exact(
                    dflash2_draft_logits_.data() + static_cast<size_t>(p) * vocab,
                    vocab, top_k,
                    cand_ids.data() + static_cast<size_t>(p) * top_k,
                    unary_logits.data() + static_cast<size_t>(p) * top_k);
                std::memcpy(
                    step_gate.data() + static_cast<size_t>(p) * dcfg.selector_rank,
                    dflash2_gate_ws_.data() + static_cast<size_t>(p + 1u) * dcfg.selector_rank,
                    dcfg.selector_rank * sizeof(f32));
            }
            dst = dflash2_engine_.run_selector_block(
                cur_tok, can_draft, top_k, cand_ids.data(), unary_logits.data(),
                step_gate.data(), true, sel_path.data(), nullptr);
            if (!dst.is_ok()) return dst;

            draft_tokens.clear();
            for (u32 p = 0; p < can_draft; ++p) {
                draft_tokens.push_back(sel_path[p]);
                if (sel_path[p] == tokenizer_.eos_token_id()) break;
            }
            const u32 m_drafts = static_cast<u32>(draft_tokens.size());
            out_stats.dflash2_draft_blocks += 1;
            out_stats.dflash2_total_drafts += m_drafts;

            // 2. Verify [cur_tok, d_0..d_{m-1}] on the genuine 40-layer Qwen4 target with full checkpoints
            const auto t_v0 = std::chrono::steady_clock::now();
            batch_tokens.clear();
            batch_tokens.push_back(cur_tok);
            for (u32 d : draft_tokens) batch_tokens.push_back(d);
            const u64 hist_base = token_history_.size();
            dflash2_capture_.reset();
            dflash2_verify_logits_.resize(static_cast<size_t>(1u + m_drafts) * vocab);
            Status st = forward_tokens_batch(
                batch_tokens.data(), 1u + m_drafts, pos, true, dflash2_verify_logits_.data(), true);
            if (!st.is_ok()) return st;
            out_stats.dflash2_verify_ms += elapsed_ms(t_v0);

            // 3. Target-authoritative greedy accept/reject
            auto vres = verifier.verify_step(draft_tokens, dflash2_verify_logits_, {}, vocab, pos, true);
            if (!vres.is_ok()) return vres.status();
            const u32 acc = vres.value().num_draft_accepted;
            const u32 t_bonus = vres.value().accepted_tokens.back();
            out_stats.dflash2_accepted_drafts += acc;

            // 4. Emit committed prefix and rollback rejected suffix (KV + DeltaNet + PLE + token_history_)
            bool keep_going = emit_tok(cur_tok);
            for (u32 j = 0; keep_going && j < acc; ++j) {
                keep_going = emit_tok(draft_tokens[j]);
            }
            const f64 cyc_ms = elapsed_ms(t_cyc0);
            const u32 emitted_here = 1u + acc;
            const f64 per_tok_ms = cyc_ms / static_cast<f64>(emitted_here);
            for (u32 e = 0; e < emitted_here; ++e) itl_ms.push_back(per_tok_ms);

            if (!keep_going || generated_ids.size() >= max_new_tokens) {
                break;
            }
            const auto t_cr0 = std::chrono::steady_clock::now();
            if (acc < m_drafts) {
                restore_mtp_checkpoint(acc, pos + 1u + acc, hist_base + 1u + acc);
                out_stats.dflash2_rollbacks += 1;
            }
            // Campaign 025: Commit ONLY the accepted prefix (1 + acc) target hc_mixed_attn rows into draft context KV.
            if (dflash2_capture_.is_complete()) {
                Status cst = dflash2_engine_.append_context_kv(dflash2_capture_.data(), 1u + acc, pos);
                if (!cst.is_ok()) return cst;
            }
            out_stats.dflash2_commit_rollback_ms += elapsed_ms(t_cr0);
            if (adaptive_width && m_drafts > 0u) {
                const f64 step_rate = static_cast<f64>(acc) / static_cast<f64>(m_drafts);
                df_ema_accept = 0.65 * df_ema_accept + 0.35 * step_rate;
                if (df_ema_accept >= 0.70) {
                    df_cur_width = 4u;
                } else if (df_ema_accept >= 0.45) {
                    df_cur_width = 3u;
                } else {
                    df_cur_width = 2u;
                }
            }
            pos += 1u + acc;
            cur_tok = t_bonus;
        }
    } else if (!use_mtp) {
        for (u32 step = 0; step < max_new_tokens; ++step) {
            if (should_cancel && should_cancel()) {
                out_stats.cancelled = true;
                break;
            }
            const auto t_tok0 = std::chrono::steady_clock::now();
            const auto t_samp0 = std::chrono::steady_clock::now();
            const u32 next_id = samp.sample(logits_.data(), qwen_cfg_.vocab_size, generated_ids);
            if (cfg_.enable_profile) active_profile_.sampler_ms += elapsed_ms(t_samp0);
            if (next_id == tokenizer_.eos_token_id()) {
                break;
            }
            generated_ids.push_back(next_id);
            const std::string piece = tokenizer_.decode({next_id}, false);
            output_text += piece;
            if (on_token) {
                on_token(piece);
            }
            if (step + 1 < max_new_tokens) {
                if (dflash2_loaded_) {
                    dflash2_capture_.reset();
                }
                const auto t_fwd0 = std::chrono::steady_clock::now();
                const u32 cur_pos = pos++;
                Status st = forward_token(next_id, cur_pos);
                if (!st.is_ok()) return st;
                if (cfg_.enable_profile) {
                    active_profile_.decode_forward_ms += elapsed_ms(t_fwd0);
                    active_profile_.decode_tokens += 1;
                }
                if (dflash2_loaded_ && dflash2_capture_.is_complete()) {
                    out_stats.dflash2_hc_capture_complete = true;
                    Status dst = dflash2_engine_.forward_block(
                        dflash2_capture_.data(), 1u, cur_pos,
                        dflash2_hidden_ws_.data(), dflash2_gate_ws_.data());
                    if (!dst.is_ok()) return dst;
                    out_stats.dflash2_draft_ms += dflash2_engine_.last_stats().total_draft_ms;
                    out_stats.dflash2_draft_blocks += 1;
                }
            }
            itl_ms.push_back(elapsed_ms(t_tok0));
        }
    } else {
        out_stats.mtp_enabled = true;
        mtp::MtpVerifier verifier(sampling.seed);
        const u32 vocab = qwen_cfg_.vocab_size;
        const u32 k_drafts = (std::min<u32>)(4u, cfg_.mtp_draft_steps);
        allocate_mtp_checkpoints(k_drafts);
        mtp_verify_logits_.resize(static_cast<size_t>(k_drafts + 1u) * vocab);
        std::memcpy(mtp_h_cur_.data(), streams_.data(), hc_dim * sizeof(f32));

        u32 cur_tok = samp.sample(logits_.data(), vocab, generated_ids);
        f64 ema_accept = 0.70;
        f64 ema_ord_ms = 92.0;
        f64 ema_draft_per_k_ms = 12.0;
        f64 ema_verify_ms_k1 = 135.0;
        f64 ema_verify_ms_k2 = 165.0;
        u32 adaptive_pause_rem = 0u;
        std::vector<u32> batch_tokens;
        std::vector<u32> draft_tokens;
        batch_tokens.reserve(k_drafts + 1u);
        draft_tokens.reserve(k_drafts);

        while (generated_ids.size() < max_new_tokens) {
            if (should_cancel && should_cancel()) {
                out_stats.cancelled = true;
                break;
            }
            if (cur_tok == tokenizer_.eos_token_id()) {
                break;
            }

            const auto t_cyc0 = std::chrono::steady_clock::now();
            const u32 rem_tokens = max_new_tokens - static_cast<u32>(generated_ids.size());
            u32 target_k = k_drafts;
            if (cfg_.mtp_cascade_utility) {
                // Cascade-style utility U(K) = (1 + E[acc|K]) / ((draft(K) + verify(K)) / ordinary_ms)
                const f64 exp_acc_1 = ema_accept;
                const f64 exp_acc_2 = ema_accept + ema_accept * ema_accept;
                const f64 u1 = (1.0 + exp_acc_1) / ((ema_draft_per_k_ms + ema_verify_ms_k1) / (std::max)(1.0, ema_ord_ms));
                const f64 u2 = (k_drafts >= 2u)
                    ? ((1.0 + exp_acc_2) / ((2.0 * ema_draft_per_k_ms + ema_verify_ms_k2) / (std::max)(1.0, ema_ord_ms)))
                    : 0.0;
                if (adaptive_pause_rem > 0u) {
                    --adaptive_pause_rem;
                    target_k = 0u;
                } else if (u1 < 1.0 && u2 < 1.0) {
                    adaptive_pause_rem = 5u;
                    target_k = 0u;
                } else if (u2 >= u1 && k_drafts >= 2u) {
                    target_k = 2u;
                } else {
                    target_k = 1u;
                }
            } else if (cfg_.mtp_adaptive) {
                if (adaptive_pause_rem > 0u) {
                    --adaptive_pause_rem;
                    target_k = 0u;
                } else if (ema_accept < 0.45) {
                    adaptive_pause_rem = 5u;
                    target_k = 0u;
                } else if (ema_accept < 0.65) {
                    target_k = (std::min<u32>)(1u, k_drafts);
                } else {
                    target_k = (std::min<u32>)(2u, k_drafts);
                }
            }
            const u32 can_draft = (target_k > 0u && rem_tokens > 1u && pos + target_k + 1u < cfg_.max_seq_len)
                ? (std::min<u32>)(target_k, rem_tokens - 1u)
                : 0u;

            if (can_draft == 0u) {
                generated_ids.push_back(cur_tok);
                const std::string piece = tokenizer_.decode({cur_tok}, false);
                output_text += piece;
                if (on_token) on_token(piece);
                if (generated_ids.size() < max_new_tokens) {
                    const auto t_o0 = std::chrono::steady_clock::now();
                    Status st = forward_token(cur_tok, pos++);
                    if (!st.is_ok()) return st;
                    ema_ord_ms = 0.65 * ema_ord_ms + 0.35 * elapsed_ms(t_o0);
                    std::memcpy(mtp_h_cur_.data(), streams_.data(), hc_dim * sizeof(f32));
                    cur_tok = samp.sample(logits_.data(), vocab, generated_ids);
                }
                itl_ms.push_back(elapsed_ms(t_cyc0));
                continue;
            }

            // 1. Draft `can_draft` speculative tokens using MTP blk.40
            const auto t_d0 = std::chrono::steady_clock::now();
            draft_tokens.clear();
            const u32 mtp_kv_base = mtp_kv_state_.seq_len;
            std::memcpy(mtp_h_tmp_.data(), mtp_h_cur_.data(), hc_dim * sizeof(f32));
            u32 mtp_tok = cur_tok;
            for (u32 k = 0; k < can_draft; ++k) {
                Status st = step_mtp_draft(
                    mtp_tok, pos + k + 1u, mtp_h_tmp_.data(), mtp_h_next_.data(), mtp_logits_.data(), true);
                if (!st.is_ok()) return st;
                const u32 d = samp.sample(mtp_logits_.data(), vocab, generated_ids);
                draft_tokens.push_back(d);
                mtp_tok = d;
                std::memcpy(mtp_h_tmp_.data(), mtp_h_next_.data(), hc_dim * sizeof(f32));
                if (d == tokenizer_.eos_token_id()) {
                    break;
                }
            }
            const f64 step_draft_ms = elapsed_ms(t_d0);
            out_stats.mtp_draft_ms += step_draft_ms;
            out_stats.mtp_draft_steps += 1;
            const u32 m_drafts = static_cast<u32>(draft_tokens.size());
            out_stats.mtp_total_drafts += m_drafts;
            if (m_drafts > 0u) {
                ema_draft_per_k_ms = 0.65 * ema_draft_per_k_ms + 0.35 * (step_draft_ms / static_cast<f64>(m_drafts));
            }

            // 2. Verify [cur_tok, d_1..d_m] in one batched trunk pass
            const auto t_v0 = std::chrono::steady_clock::now();
            batch_tokens.clear();
            batch_tokens.push_back(cur_tok);
            for (u32 d : draft_tokens) batch_tokens.push_back(d);
            const u64 hist_base = token_history_.size();
            // Size the buffer before the pass writes into it: growing it afterwards would zero the
            // newest rows (argmax of an all-zero row is token 0, "!").
            mtp_verify_logits_.resize(static_cast<size_t>(m_drafts + 1u) * vocab);
            Status st = forward_tokens_batch(
                batch_tokens.data(), 1u + m_drafts, pos, true, mtp_verify_logits_.data(), true);
            if (!st.is_ok()) return st;
            const f64 step_ver_ms = elapsed_ms(t_v0);
            out_stats.mtp_verify_ms += step_ver_ms;
            if (m_drafts == 1u) {
                ema_verify_ms_k1 = 0.65 * ema_verify_ms_k1 + 0.35 * step_ver_ms;
            } else if (m_drafts == 2u) {
                ema_verify_ms_k2 = 0.65 * ema_verify_ms_k2 + 0.35 * step_ver_ms;
            }

            // Note: verify_step(..., greedy=true) uses argmax directly on logits (order-preserving with softmax).
            // Apply repetition/presence penalties consistently so MTP never bypasses anti-repetition.
            if (sampling.repeat_penalty != 1.0f || sampling.presence_penalty != 0.0f) {
                for (u32 row = 0; row <= m_drafts; ++row) {
                    samp.apply_penalties(
                        mtp_verify_logits_.data() + static_cast<size_t>(row) * vocab,
                        vocab,
                        generated_ids);
                }
            }
            auto vres = verifier.verify_step(draft_tokens, mtp_verify_logits_, {}, vocab, pos, true);
            if (!vres.is_ok()) return vres.status();
            const u32 acc = vres.value().num_draft_accepted;
            const u32 t_bonus = vres.value().accepted_tokens.back();
            out_stats.mtp_accepted_drafts += acc;
            if ((cfg_.mtp_adaptive || cfg_.mtp_cascade_utility) && m_drafts > 0u) {
                const f64 step_rate = static_cast<f64>(acc) / static_cast<f64>(m_drafts);
                ema_accept = 0.65 * ema_accept + 0.35 * step_rate;
            }

            // Emit committed cur_tok + acc accepted drafts
            auto emit_tok = [&](u32 id) -> bool {
                if (id == tokenizer_.eos_token_id() || generated_ids.size() >= max_new_tokens) {
                    return false;
                }
                generated_ids.push_back(id);
                const std::string piece = tokenizer_.decode({id}, false);
                output_text += piece;
                if (on_token) on_token(piece);
                return true;
            };
            bool keep_going = emit_tok(cur_tok);
            for (u32 j = 0; keep_going && j < acc; ++j) {
                keep_going = emit_tok(draft_tokens[j]);
            }

            const f64 cyc_ms = elapsed_ms(t_cyc0);
            const u32 emitted_here = 1u + acc;
            const f64 per_tok_ms = cyc_ms / static_cast<f64>(emitted_here);
            for (u32 e = 0; e < emitted_here; ++e) {
                itl_ms.push_back(per_tok_ms);
            }

            if (!keep_going || generated_ids.size() >= max_new_tokens) {
                break;
            }

            // Rollback rejected draft state if acc < m_drafts
            if (acc < m_drafts) {
                restore_mtp_checkpoint(acc, pos + 1u + acc, hist_base + 1u + acc);
            }
            if (gpu_dn_ && gpu_dn_states_synced_) {
                gpu_dn_->commit(acc);
            }
            const u32 mtp_keep = (std::min<u32>)(mtp_kv_state_.seq_len, mtp_kv_base + 1u + acc);
            mtp_kv_state_.seq_len = mtp_keep;
            // If all drafts were accepted (acc == m_drafts >= 1), feed last accepted draft through blk.40 KV to avoid gap
            if (acc > 0 && acc == m_drafts) {
                st = step_mtp_draft(
                    draft_tokens[acc - 1u],
                    pos + acc + 1u,
                    streams_batch_.data() + static_cast<size_t>(acc - 1u) * hc_dim,
                    nullptr,
                    nullptr,
                    false);
                if (!st.is_ok()) return st;
            }

            // Advance trunk hidden state and next uncommitted token
            std::memcpy(mtp_h_cur_.data(), streams_batch_.data() + static_cast<size_t>(acc) * hc_dim,
                        hc_dim * sizeof(f32));
            pos += (1u + acc);
            cur_tok = t_bonus;
        }
    }
    profiling_decode_phase_ = false;
    moe_ws_.profile_timing = false;
    if (out_stats.cancelled) {
        out_stats.finish_reason = "cancelled";
    } else if (generated_ids.size() >= static_cast<size_t>(max_new_tokens) && max_new_tokens > 0u) {
        if (unlimited) {
            out_stats.finish_reason = "stop";
            out_stats.truncated_by_context = true;
        } else {
            out_stats.finish_reason = "length";
        }
    } else {
        out_stats.finish_reason = "stop";
    }
    active_profile_.moe_router_ms = moe_ws_.router_ms;
    active_profile_.moe_routed_b1_ms = moe_ws_.routed_b1_ms;
    active_profile_.moe_routed_b2_ms = moe_ws_.routed_b2_ms;
    active_profile_.moe_shared_ms += moe_ws_.shared_ms;
    active_profile_.indexer_score_ms = 0.0;
    active_profile_.indexer_topk_ms = 0.0;
    active_profile_.indexer_gqa_ms = 0.0;
    active_profile_.indexer_scored_pairs = 0;
    active_profile_.indexer_avx2_calls = 0;
    active_profile_.indexer_cuda_calls = 0;
    for (u32 l = 0; l < qwen_cfg_.num_hidden_layers; ++l) {
        if (qwen_cfg_.is_full_attention_layer(l)) {
            const auto& ist = kv_states_[l].indexer_stats;
            active_profile_.indexer_score_ms += ist.score_ms;
            active_profile_.indexer_topk_ms += ist.topk_ms;
            active_profile_.indexer_gqa_ms += ist.gqa_ms;
            active_profile_.indexer_scored_pairs += ist.total_scored_pairs;
            active_profile_.indexer_avx2_calls += ist.avx2_calls;
            active_profile_.indexer_cuda_calls += ist.cuda_calls;
        }
    }
    out_stats.profile = active_profile_;
    out_stats.decode_ms = elapsed_ms(t_dec0);
    out_stats.generated_tokens = static_cast<u32>(generated_ids.size());
    out_stats.decode_tok_per_s = out_stats.decode_ms > 0.0
        ? (static_cast<f64>(generated_ids.size()) * 1000.0 / out_stats.decode_ms)
        : 0.0;
    if (out_stats.mtp_enabled) {
        out_stats.mtp_accept_rate = out_stats.mtp_total_drafts > 0
            ? static_cast<f64>(out_stats.mtp_accepted_drafts) / static_cast<f64>(out_stats.mtp_total_drafts)
            : 0.0;
        out_stats.mtp_accept_tok_per_s = out_stats.decode_ms > 0.0
            ? (static_cast<f64>(out_stats.mtp_accepted_drafts) * 1000.0 / out_stats.decode_ms)
            : 0.0;
    }

    if (!itl_ms.empty()) {
        std::sort(itl_ms.begin(), itl_ms.end());
        out_stats.median_itl_ms = itl_ms[itl_ms.size() / 2];
        const size_t p90_idx = (std::min)(itl_ms.size() - 1, (itl_ms.size() * 90) / 100);
        const size_t p95_idx = (std::min)(itl_ms.size() - 1, (itl_ms.size() * 95) / 100);
        const size_t p99_idx = (std::min)(itl_ms.size() - 1, (itl_ms.size() * 99) / 100);
        out_stats.p90_itl_ms = itl_ms[p90_idx];
        out_stats.p95_itl_ms = itl_ms[p95_idx];
        out_stats.p99_itl_ms = itl_ms[p99_idx];
    }
    if (expert_predictor_.active()) {
        out_stats.routing_stats = expert_predictor_.stats();
    }
    if (expert_cache_.enabled()) {
        out_stats.expert_cache_stats = expert_cache_.stats();
    }
    if (cfg_.enable_memory_stats) {
        PROCESS_MEMORY_COUNTERS pmc1{};
        IO_COUNTERS ioc1{};
        GetProcessMemoryInfo(GetCurrentProcess(), &pmc1, sizeof(pmc1));
        GetProcessIoCounters(GetCurrentProcess(), &ioc1);
        out_stats.mem_stats.logical_active_bytes = static_cast<u64>(generated_ids.size()) * 3273073664ULL;
        out_stats.mem_stats.os_page_faults_decode = (pmc1.PageFaultCount >= pmc0.PageFaultCount) ? (pmc1.PageFaultCount - pmc0.PageFaultCount) : 0;
        out_stats.mem_stats.os_read_ops_decode = (ioc1.ReadOperationCount >= ioc0.ReadOperationCount) ? (ioc1.ReadOperationCount - ioc0.ReadOperationCount) : 0;
        out_stats.mem_stats.os_read_bytes_decode = (ioc1.ReadTransferCount >= ioc0.ReadTransferCount) ? (ioc1.ReadTransferCount - ioc0.ReadTransferCount) : 0;
        if (cuda_ && cuda_->is_available()) {
            out_stats.mem_stats.pcie_h2d_bytes_decode = cuda_->pcie_h2d_bytes();
            out_stats.mem_stats.pcie_d2h_bytes_decode = cuda_->pcie_d2h_bytes();
        }
        if (ple_pager_) {
            const u64 b1 = ple_pager_->stats().bytes_paged_in;
            out_stats.mem_stats.ple_ssd_bytes_decode = (b1 >= ple_bytes0) ? (b1 - ple_bytes0) : 0;
        }
        out_stats.mem_stats.decode_working_set_mb = static_cast<u64>(pmc1.WorkingSetSize) / (1024ULL * 1024ULL);
    }

    if (ple_pager_) {
        auto ps = ple_pager_->stats();
        out_stats.ple_cache_hits = ps.page_hits;
        out_stats.ple_cache_misses = ps.page_misses;
    }
    out_stats.cpu_ops = cpu_ops_;
    out_stats.gpu_ops = gpu_ops_;
    out_stats.peak_ram_mb = get_process_working_set_mb();
    if (cuda_ && cuda_->is_available()) {
        out_stats.peak_vram_mb = cuda_->vram_allocated_bytes() / (1024ULL * 1024ULL);
    }
    return output_text;
}

kv::KvCacheTelemetry Qwen4Engine::kv_telemetry() const {
    if (kv_hierarchy_.is_initialized()) {
        return kv_hierarchy_.telemetry();
    }
    return kv::KvCacheTelemetry{};
}

kv::KvCacheMode Qwen4Engine::kv_effective_mode() const {
    if (kv_hierarchy_.is_initialized()) {
        return kv_hierarchy_.effective_mode();
    }
    return cfg_.kv_config.mode;
}

}  // namespace wininfer::runtime
