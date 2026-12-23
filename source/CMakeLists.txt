cmake_minimum_required(VERSION 3.25)
project(WinInfer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(WININFER_ENABLE_CUDA "Enable optional CUDA backend" ON)
option(WININFER_BUILD_TESTS "Build WinInfer unit and integration tests" ON)
option(WININFER_BUILD_BENCHMARKS "Build WinInfer benchmarks" ON)

include(CheckLanguage)
if(WININFER_ENABLE_CUDA)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_ARCHITECTURES 75)
        message(STATUS "WinInfer: CUDA enabled (${CMAKE_CUDA_COMPILER})")
    else()
        set(WININFER_ENABLE_CUDA OFF)
        message(STATUS "WinInfer: CUDA compiler not found, building CPU-only")
    endif()
endif()

if(MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/W4;/WX;/permissive-;/EHsc;/utf-8>")
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Werror>")
endif()

# Core + Diagnostics
add_library(wininfer_core STATIC
    src/core/status.cpp
    src/diagnostics/logger.cpp
    src/diagnostics/hardware_info.cpp
)
target_include_directories(wininfer_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
if(WIN32)
    target_link_libraries(wininfer_core PUBLIC advapi32)
endif()

# GGUF, Tensor, Quantization (Agent B)
add_library(wininfer_gguf_quant STATIC
    src/gguf/gguf_parser.cpp
    src/tensor/mmap_loader.cpp
    src/quant/quant_decode.cpp
)
target_link_libraries(wininfer_gguf_quant PUBLIC wininfer_core)

# CPU TurboCore (Agent C)
add_library(wininfer_cpu STATIC
    src/cpu/thread_pool.cpp
    src/cpu/ops_ref.cpp
    src/cpu/ops_avx2.cpp
)
if(MSVC)
    set_source_files_properties(src/cpu/ops_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()
target_link_libraries(wininfer_cpu PUBLIC wininfer_core wininfer_gguf_quant)

# HyperCache, Storage, PLE (Agent E)
add_library(wininfer_hypercache STATIC
    src/storage/async_io.cpp
    src/hypercache/block_store.cpp
    src/ple/ple_pager.cpp
)
target_link_libraries(wininfer_hypercache PUBLIC wininfer_core)

# KV Cache Hierarchy, BlockStore & Compression (Campaign 008)
add_library(wininfer_kv STATIC
    src/kv/kv_block_store.cpp
    src/kv/kv_quant.cpp
    src/kv/kv_hierarchy.cpp
)
target_link_libraries(wininfer_kv PUBLIC wininfer_hypercache)
if(WININFER_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(wininfer_kv PUBLIC WININFER_ENABLE_CUDA WININFER_HAS_CUDA)
    target_link_libraries(wininfer_kv PUBLIC CUDA::cudart)
endif()

# CUDA & Hybrid Scheduler (Agent F)
set(WININFER_CUDA_SOURCES
    src/cuda/cuda_backend.cpp
    src/scheduler/hybrid_scheduler.cpp
)
if(WININFER_ENABLE_CUDA)
    list(APPEND WININFER_CUDA_SOURCES src/cuda/cuda_kernels.cu src/cuda/cuda_deltanet.cu src/cuda/cuda_moe_offload.cu)
endif()
add_library(wininfer_cuda_sched STATIC ${WININFER_CUDA_SOURCES})
target_link_libraries(wininfer_cuda_sched PUBLIC wininfer_core)
if(WININFER_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(wininfer_cuda_sched PUBLIC WININFER_ENABLE_CUDA)
    target_link_libraries(wininfer_cuda_sched PUBLIC CUDA::cudart)
    set_source_files_properties(src/cuda/cuda_kernels.cu PROPERTIES COMPILE_OPTIONS "-Xcompiler=/W3")
    set_source_files_properties(src/cuda/cuda_moe_offload.cu PROPERTIES COMPILE_OPTIONS "-Xcompiler=/W3;-Xcompiler=/arch:AVX2")
endif()

# Qwen4 Architecture, MoE, Attention, Recurrent, Tokenizer, Sampler (Agent D)
add_library(wininfer_qwen4 STATIC
    src/qwen4/qwen4_config.cpp
    src/moe/expert_cache.cpp
    src/moe/expert_predictor.cpp
    src/moe/moe_router.cpp
    src/recurrent/gated_deltanet.cpp
    src/attention/qwen_sparse_attn.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/sampler/sampler.cpp
)
if(MSVC)
    set_source_files_properties(
        src/moe/moe_router.cpp
        src/recurrent/gated_deltanet.cpp
        src/attention/qwen_sparse_attn.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
    )
endif()
target_link_libraries(wininfer_qwen4 PUBLIC wininfer_core wininfer_gguf_quant wininfer_cpu wininfer_cuda_sched wininfer_kv)

# MTP Speculative Verification (Agent A)
add_library(wininfer_mtp STATIC
    src/mtp/mtp_engine.cpp
)
target_link_libraries(wininfer_mtp PUBLIC wininfer_core)

# Campaign 017/020/021: DFlash2 draft operators + 5-layer engine
add_library(wininfer_dflash2 STATIC src/dflash2/dflash2_ops.cpp src/dflash2/dflash2_engine.cpp)
target_include_directories(wininfer_dflash2 PUBLIC include)
target_link_libraries(wininfer_dflash2 PUBLIC wininfer_core wininfer_cpu wininfer_gguf_quant)
if(MSVC)
    target_compile_options(wininfer_dflash2 PRIVATE /arch:AVX2)
endif()

# Qwen4 Runtime Engine (Agent A)
add_library(wininfer_runtime STATIC
    src/runtime/qwen4_engine.cpp
)
if(MSVC)
    set_source_files_properties(src/runtime/qwen4_engine.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()
target_link_libraries(wininfer_runtime PUBLIC
    wininfer_core
    wininfer_gguf_quant
    wininfer_cpu
    wininfer_hypercache
    wininfer_cuda_sched
    wininfer_qwen4
    wininfer_mtp
    wininfer_dflash2
)
if(WIN32)
    target_link_libraries(wininfer_runtime PUBLIC psapi)
endif()

# CLI
add_executable(wininfer_cli
    src/cli/main.cpp
    src/cli/serve_cmd.cpp
)
target_link_libraries(wininfer_cli PRIVATE wininfer_runtime)

if(WININFER_BUILD_TESTS)
    enable_testing()

    add_executable(wininfer_test_core tests/test_core.cpp)
    target_link_libraries(wininfer_test_core PRIVATE wininfer_core)
    add_test(NAME wininfer_test_core COMMAND wininfer_test_core)

    add_executable(wininfer_test_gguf tests/test_gguf.cpp)
    target_link_libraries(wininfer_test_gguf PRIVATE wininfer_gguf_quant)
    add_test(NAME wininfer_test_gguf COMMAND wininfer_test_gguf)

    add_executable(wininfer_test_quant tests/test_quant.cpp)
    target_link_libraries(wininfer_test_quant PRIVATE wininfer_gguf_quant)
    add_test(NAME wininfer_test_quant COMMAND wininfer_test_quant)

    add_executable(wininfer_test_cpu tests/test_cpu.cpp)
    if(MSVC)
        set_source_files_properties(tests/test_cpu.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
    target_link_libraries(wininfer_test_cpu PRIVATE wininfer_cpu wininfer_gguf_quant)
    add_test(NAME wininfer_test_cpu COMMAND wininfer_test_cpu)

    add_executable(wininfer_test_hypercache tests/test_hypercache.cpp)
    target_link_libraries(wininfer_test_hypercache PRIVATE wininfer_hypercache)
    add_test(NAME wininfer_test_hypercache COMMAND wininfer_test_hypercache)

    add_executable(wininfer_test_cuda tests/test_cuda.cpp)
    target_link_libraries(wininfer_test_cuda PRIVATE wininfer_cuda_sched)
    add_test(NAME wininfer_test_cuda COMMAND wininfer_test_cuda)

    add_executable(wininfer_test_qwen4_arch tests/test_qwen4_arch.cpp)
    if(MSVC)
        set_source_files_properties(tests/test_qwen4_arch.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
    target_link_libraries(wininfer_test_qwen4_arch PRIVATE wininfer_qwen4)
    add_test(NAME wininfer_test_qwen4_arch COMMAND wininfer_test_qwen4_arch)

    add_executable(wininfer_test_mtp tests/test_mtp.cpp)
    target_link_libraries(wininfer_test_mtp PRIVATE wininfer_mtp)
    add_test(NAME wininfer_test_mtp COMMAND wininfer_test_mtp)

    add_executable(wininfer_test_predictor tests/test_predictor.cpp)
    target_link_libraries(wininfer_test_predictor PRIVATE wininfer_qwen4)
    add_test(NAME wininfer_test_predictor COMMAND wininfer_test_predictor)

    add_executable(wininfer_test_expert_cache tests/test_expert_cache.cpp)
    target_link_libraries(wininfer_test_expert_cache PRIVATE wininfer_qwen4)
    add_test(NAME wininfer_test_expert_cache COMMAND wininfer_test_expert_cache)

    add_executable(wininfer_test_kv_block_store tests/test_kv_block_store.cpp)
    target_link_libraries(wininfer_test_kv_block_store PRIVATE wininfer_kv)
    add_test(NAME wininfer_test_kv_block_store COMMAND wininfer_test_kv_block_store)

    add_executable(wininfer_test_kv_quant tests/test_kv_quant.cpp)
    target_link_libraries(wininfer_test_kv_quant PRIVATE wininfer_kv)
    add_test(NAME wininfer_test_kv_quant COMMAND wininfer_test_kv_quant)

    add_executable(wininfer_test_kv_hierarchy tests/test_kv_hierarchy.cpp)
    target_link_libraries(wininfer_test_kv_hierarchy PRIVATE wininfer_kv)
    add_test(NAME wininfer_test_kv_hierarchy COMMAND wininfer_test_kv_hierarchy)
endif()

if(WININFER_BUILD_BENCHMARKS)
    add_executable(wininfer_bench_cpu benchmarks/bench_cpu.cpp)
    if(MSVC)
        set_source_files_properties(benchmarks/bench_cpu.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
    target_link_libraries(wininfer_bench_cpu PRIVATE wininfer_cpu)

    add_executable(wininfer_bench_storage benchmarks/bench_storage.cpp)
    target_link_libraries(wininfer_bench_storage PRIVATE wininfer_hypercache)

    add_executable(wininfer_bench_gpu benchmarks/bench_gpu.cpp)
    target_link_libraries(wininfer_bench_gpu PRIVATE wininfer_cuda_sched)
endif()

# Campaign 017/020/021: DFlash2 tests

add_executable(wininfer_test_dflash2_ops tests/test_dflash2_ops.cpp)
target_link_libraries(wininfer_test_dflash2_ops PRIVATE wininfer_dflash2)
if(MSVC)
    target_compile_options(wininfer_test_dflash2_ops PRIVATE /arch:AVX2)
endif()
add_test(NAME wininfer_test_dflash2_ops COMMAND wininfer_test_dflash2_ops)

add_executable(wininfer_test_dflash2_engine tests/test_dflash2_engine.cpp)
target_link_libraries(wininfer_test_dflash2_engine PRIVATE wininfer_dflash2)
if(MSVC)
    target_compile_options(wininfer_test_dflash2_engine PRIVATE /arch:AVX2)
endif()
add_test(NAME wininfer_test_dflash2_engine COMMAND wininfer_test_dflash2_engine)

add_executable(wininfer_test_dflash2_verify tests/test_dflash2_verify.cpp)
target_link_libraries(wininfer_test_dflash2_verify PRIVATE wininfer_dflash2 wininfer_mtp)
if(MSVC)
    target_compile_options(wininfer_test_dflash2_verify PRIVATE /arch:AVX2)
endif()
add_test(NAME wininfer_test_dflash2_verify COMMAND wininfer_test_dflash2_verify)

if(WININFER_ENABLE_CUDA)
    add_executable(wininfer_test_deltanet_gpu tests/test_deltanet_gpu.cpp)
    target_link_libraries(wininfer_test_deltanet_gpu PRIVATE wininfer_cuda_sched wininfer_qwen4)
    add_test(NAME wininfer_test_deltanet_gpu COMMAND wininfer_test_deltanet_gpu)

    add_executable(wininfer_test_shared_gpu tests/test_shared_gpu.cpp)
    target_link_libraries(wininfer_test_shared_gpu PRIVATE wininfer_cuda_sched wininfer_qwen4)
    add_test(NAME wininfer_test_shared_gpu COMMAND wininfer_test_shared_gpu)
endif()

add_executable(wininfer_test_longctx_kv tests/test_longctx_kv.cpp)
target_link_libraries(wininfer_test_longctx_kv PRIVATE wininfer_qwen4)
add_test(NAME wininfer_test_longctx_kv COMMAND wininfer_test_longctx_kv)

add_executable(wininfer_test_prefix_cache tests/test_prefix_cache.cpp)
target_link_libraries(wininfer_test_prefix_cache PRIVATE wininfer_core)
add_test(NAME wininfer_test_prefix_cache COMMAND wininfer_test_prefix_cache)

add_executable(wininfer_test_serve_protocol tests/test_serve_protocol.cpp)
target_link_libraries(wininfer_test_serve_protocol PRIVATE wininfer_core)
add_test(NAME wininfer_test_serve_protocol COMMAND wininfer_test_serve_protocol $<TARGET_FILE:wininfer_cli>)

add_executable(wininfer_test_serve_warm tests/test_serve_warm.cpp)
target_link_libraries(wininfer_test_serve_warm PRIVATE wininfer_core)
add_test(NAME wininfer_test_serve_warm COMMAND wininfer_test_serve_warm $<TARGET_FILE:wininfer_cli>)

add_executable(wininfer_test_caps tests/test_caps.cpp)
target_link_libraries(wininfer_test_caps PRIVATE wininfer_core)
add_test(NAME wininfer_test_caps COMMAND wininfer_test_caps $<TARGET_FILE:wininfer_cli>)

add_executable(wininfer_test_q2k_q3k tests/test_q2k_q3k.cpp)
target_link_libraries(wininfer_test_q2k_q3k PRIVATE wininfer_cpu)
if(MSVC)
    target_compile_options(wininfer_test_q2k_q3k PRIVATE /arch:AVX2)
endif()
add_test(NAME wininfer_test_q2k_q3k COMMAND wininfer_test_q2k_q3k)

add_executable(wininfer_test_quant_formats tests/test_quant_formats.cpp)
target_link_libraries(wininfer_test_quant_formats PRIVATE wininfer_cpu wininfer_gguf_quant)
if(MSVC)
    target_compile_options(wininfer_test_quant_formats PRIVATE /arch:AVX2)
endif()
add_test(NAME wininfer_test_quant_formats COMMAND wininfer_test_quant_formats)
