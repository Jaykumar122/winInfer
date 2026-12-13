// Owner: Agent B (GGUF, Tensor and Quantization)

#include "test_assert.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/quant/quant_decode.hpp"
#include "wininfer/quant/quant_types.hpp"
#include "wininfer/tensor/mmap_loader.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace wininfer;

template <typename T>
void append_pod(std::vector<u8>& buf, const T& v) {
    const std::size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &v, sizeof(T));
}

void append_gguf_string(std::vector<u8>& buf, const std::string& s) {
    const u64 len = static_cast<u64>(s.size());
    append_pod(buf, len);
    buf.insert(buf.end(), s.begin(), s.end());
}

void pad_to_alignment(std::vector<u8>& buf, u32 alignment) {
    while ((buf.size() % alignment) != 0) {
        buf.push_back(0);
    }
}

std::vector<u8> build_synthetic_gguf(u32 alignment, const std::string& tensor_name, f32 fill_val) {
    std::vector<u8> buf;

    // Header: magic, version=3, tensor_count=2, kv_count=4
    append_pod(buf, GGUF_MAGIC);
    append_pod(buf, GGUF_VERSION_3);
    append_pod(buf, u64{2});
    append_pod(buf, u64{4});

    // KV 1: general.architecture (string)
    append_gguf_string(buf, "general.architecture");
    append_pod(buf, static_cast<u32>(GgufValueType::String));
    append_gguf_string(buf, "wininfer_test");

    // KV 2: general.alignment (uint32)
    append_gguf_string(buf, "general.alignment");
    append_pod(buf, static_cast<u32>(GgufValueType::Uint32));
    append_pod(buf, alignment);

    // KV 3: test.flag (bool)
    append_gguf_string(buf, "test.flag");
    append_pod(buf, static_cast<u32>(GgufValueType::Bool));
    append_pod(buf, u8{1});

    // KV 4: test.nested_array (array of arrays of int32)
    append_gguf_string(buf, "test.nested_array");
    append_pod(buf, static_cast<u32>(GgufValueType::Array));
    append_pod(buf, static_cast<u32>(GgufValueType::Array));
    append_pod(buf, u64{2});
    // Sub-array 0: [10, -20]
    append_pod(buf, static_cast<u32>(GgufValueType::Int32));
    append_pod(buf, u64{2});
    append_pod(buf, i32{10});
    append_pod(buf, i32{-20});
    // Sub-array 1: [30]
    append_pod(buf, static_cast<u32>(GgufValueType::Int32));
    append_pod(buf, u64{1});
    append_pod(buf, i32{30});

    // Tensor 0: 4x2 F32 = 8 elements = 32 bytes
    append_gguf_string(buf, tensor_name);
    append_pod(buf, u32{2});
    append_pod(buf, u64{4});
    append_pod(buf, u64{2});
    append_pod(buf, static_cast<u32>(GGMLType::F32));
    append_pod(buf, u64{0});

    // Tensor 1: 32 Q8_0 = 34 bytes, aligned at next alignment boundary
    const u64 t1_rel = ((32u + alignment - 1u) / alignment) * alignment;
    append_gguf_string(buf, tensor_name + ".q8");
    append_pod(buf, u32{1});
    append_pod(buf, u64{32});
    append_pod(buf, static_cast<u32>(GGMLType::Q8_0));
    append_pod(buf, t1_rel);

    // Align to tensor_data_offset
    pad_to_alignment(buf, alignment);

    // Tensor 0 payload: 8 floats
    for (int i = 0; i < 8; ++i) {
        append_pod(buf, fill_val + static_cast<f32>(i));
    }
    pad_to_alignment(buf, alignment);

    // Tensor 1 payload: Q8_0 block (scale = 0.5 in F16 = 0x3800, 32 x i8 = 2)
    append_pod(buf, f32_to_f16(0.5f));
    for (int i = 0; i < 32; ++i) {
        append_pod(buf, static_cast<i8>(2));
    }

    return buf;
}

void test_synthetic_roundtrip_and_mmap() {
    const std::vector<u8> bytes = build_synthetic_gguf(64u, "blk.0.weight", 1.5f);

    const Result<GgufFile> mem_res = GgufFile::parse_memory(bytes.data(), bytes.size());
    if (!mem_res.is_ok()) {
        std::cout << "parse_memory failed: " << mem_res.status().to_string() << "\n" << std::flush;
    }
    WININFER_CHECK(mem_res.is_ok());
    const GgufFile& gf = mem_res.value();

    WININFER_CHECK(gf.version() == 3);
    WININFER_CHECK(gf.alignment() == 64);
    WININFER_CHECK(gf.tensors().size() == 2);

    const GgufValue* arch = gf.get_metadata("general.architecture");
    WININFER_CHECK(arch != nullptr && arch->as_string() != nullptr);
    WININFER_CHECK(*arch->as_string() == "wininfer_test");

    const GgufValue* flag = gf.get_metadata("test.flag");
    WININFER_CHECK(flag != nullptr && flag->as_bool().has_value() && *flag->as_bool());

    const GgufValue* nested = gf.get_metadata("test.nested_array");
    WININFER_CHECK(nested != nullptr && nested->as_array() != nullptr);
    const GgufArray* outer = nested->as_array();
    WININFER_CHECK(outer->elements.size() == 2);
    WININFER_CHECK(outer->elements[0].as_array()->elements[1].as_int() == -20);
    WININFER_CHECK(outer->elements[1].as_array()->elements[0].as_int() == 30);

    const GgufTensorInfo* t0 = gf.find_tensor("blk.0.weight");
    WININFER_CHECK(t0 != nullptr);
    WININFER_CHECK(t0->n_dims == 2);
    WININFER_CHECK(t0->dims[0] == 4 && t0->dims[1] == 2);
    WININFER_CHECK(t0->byte_size == 32);

    std::cout << "[test_gguf] memory checks passed\n" << std::flush;
    // Write two synthetic shards to temp directory and test GgufModelSet + MappedModelLoader
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::filesystem::path shard0 = tmp_dir / "wininfer_test_shard0.gguf";
    const std::filesystem::path shard1 = tmp_dir / "wininfer_test_shard1.gguf";

    const std::vector<u8> bytes1 = build_synthetic_gguf(32u, "blk.1.weight", 10.0f);
    {
        std::ofstream f0(shard0, std::ios::binary);
        WININFER_CHECK(f0.is_open());
        f0.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    {
        std::ofstream f1(shard1, std::ios::binary);
        WININFER_CHECK(f1.is_open());
        f1.write(reinterpret_cast<const char*>(bytes1.data()), static_cast<std::streamsize>(bytes1.size()));
    }

    {
        const Result<GgufModelSet> set_res = GgufModelSet::open({shard0, shard1});
        WININFER_CHECK(set_res.is_ok());
        const GgufModelSet& model_set = set_res.value();
        WININFER_CHECK(model_set.shard_count() == 2);
        WININFER_CHECK(model_set.tensors().size() == 4);

        // Budget enforcement check (1 byte budget must fail with OutOfMemory)
        const Result<MappedModelLoader> fail_mmap = MappedModelLoader::open(model_set, 1);
        WININFER_CHECK(!fail_mmap.is_ok());
        WININFER_CHECK(fail_mmap.status().code() == StatusCode::OutOfMemory);

        // Valid mmap
        const Result<MappedModelLoader> mmap_res = MappedModelLoader::open(model_set);
        WININFER_CHECK(mmap_res.is_ok());
        const MappedModelLoader& loader = mmap_res.value();
        WININFER_CHECK(loader.total_mapped_bytes() == bytes.size() + bytes1.size());

        const GgufTensorInfo* s1_t0 = model_set.find_tensor("blk.1.weight");
        WININFER_CHECK(s1_t0 != nullptr && s1_t0->shard_index == 1);

        const Result<MappedTensorView> view0 = loader.get_tensor_view(*s1_t0);
        WININFER_CHECK(view0.is_ok() && view0.value().valid());
        f32 decoded[8]{};
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::F32, view0.value().data, decoded, 8).is_ok());
        for (int i = 0; i < 8; ++i) {
            WININFER_CHECK(decoded[i] == 10.0f + static_cast<f32>(i));
        }

        const GgufTensorInfo* s0_q8 = model_set.find_tensor("blk.0.weight.q8");
        WININFER_CHECK(s0_q8 != nullptr && s0_q8->shard_index == 0);
        const Result<MappedTensorView> view_q8 = loader.get_tensor_view(*s0_q8);
        WININFER_CHECK(view_q8.is_ok());
        f32 decoded_q8[32]{};
        WININFER_CHECK(dequantize_row_to_f32(GGMLType::Q8_0, view_q8.value().data, decoded_q8, 32).is_ok());
        for (int i = 0; i < 32; ++i) {
            WININFER_CHECK(decoded_q8[i] == 1.0f);  // 0.5 * 2
        }
    }

    std::filesystem::remove(shard0);
    std::filesystem::remove(shard1);
}

void test_malformed_gguf_rejected() {
    // Bad magic
    std::vector<u8> bad(32, 0);
    WININFER_CHECK(!GgufFile::parse_memory(bad.data(), bad.size()).is_ok());

    // Overflowing kv_count
    std::vector<u8> overflow_kv;
    append_pod(overflow_kv, GGUF_MAGIC);
    append_pod(overflow_kv, GGUF_VERSION_3);
    append_pod(overflow_kv, u64{0});
    append_pod(overflow_kv, u64{0xFFFFFFFFFFFFFFFFULL});
    const Result<GgufFile> res = GgufFile::parse_memory(overflow_kv.data(), overflow_kv.size());
    WININFER_CHECK(!res.is_ok());
    WININFER_CHECK(res.status().code() == StatusCode::ParseError);
}

void test_real_model_if_present() {
    const std::filesystem::path shard_path =
        "D:\\WinInfer\\models\\qwen4-35b-a3b\\downloads\\Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf";
    if (!std::filesystem::exists(shard_path)) {
        std::cout << "[test_gguf] Real model shard not found, skipping real-model validation.\n";
        return;
    }

    const Result<GgufFile> res = GgufFile::parse_file(shard_path);
    WININFER_CHECK(res.is_ok());
    const GgufFile& gf = res.value();

    WININFER_CHECK(gf.version() == 3 || gf.version() == 2);
    WININFER_CHECK(!gf.metadata().empty());
    WININFER_CHECK(gf.tensor_data_offset() > 0);
    WININFER_CHECK(gf.tensor_data_offset() <= gf.file_size());

    // Verify mmap on the shard works cleanly
    const Result<MappedFile> mf = MappedFile::open_read_only(shard_path);
    WININFER_CHECK(mf.is_ok());
    WININFER_CHECK(mf.value().size() == gf.file_size());

    if (!gf.tensors().empty()) {
        const auto& first_tensor = gf.tensors().front();
        const Result<MappedTensorView> tv =
            mf.value().view(first_tensor.absolute_offset, first_tensor.byte_size);
        WININFER_CHECK(tv.is_ok() && tv.value().valid());
    }

    std::cout << "[test_gguf] Validated real shard 1: version=" << gf.version()
              << ", kv_count=" << gf.metadata().size()
              << ", tensor_count=" << gf.tensors().size() << "\n";

    // Also validate multi-shard GgufModelSet if shards 2 and 3 are present
    const std::filesystem::path shard2 =
        "D:\\WinInfer\\models\\qwen4-35b-a3b\\downloads\\Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf";
    const std::filesystem::path shard3 =
        "D:\\WinInfer\\models\\qwen4-35b-a3b\\downloads\\Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf";
    if (std::filesystem::exists(shard2) && std::filesystem::exists(shard3)) {
        const Result<GgufModelSet> mset = GgufModelSet::open({shard_path, shard2, shard3});
        WININFER_CHECK(mset.is_ok());
        WININFER_CHECK(!mset.value().tensors().empty());
        std::cout << "[test_gguf] Validated full 3-shard GgufModelSet: total_tensors="
                  << mset.value().tensors().size() << "\n";
    }
}

}  // namespace

int main() {
    std::cout << "[test_gguf] Starting synthetic roundtrip...\n" << std::flush;
    test_synthetic_roundtrip_and_mmap();
    std::cout << "[test_gguf] Starting malformed check...\n" << std::flush;
    test_malformed_gguf_rejected();
    std::cout << "[test_gguf] Starting real model check...\n" << std::flush;
    test_real_model_if_present();
    std::cout << "[test_gguf] All tests passed.\n";
    return 0;
}
