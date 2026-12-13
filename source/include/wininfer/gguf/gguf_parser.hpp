#pragma once
// Owner: Agent B (GGUF, Tensor and Quantization)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/gguf/gguf_types.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace wininfer {

class GgufFile {
public:
    static Result<GgufFile> parse_file(const std::filesystem::path& path);
    static Result<GgufFile> parse_memory(
        const u8* data,
        u64 size,
        const std::string& source_name = "<memory>");

    const std::filesystem::path& path() const noexcept { return path_; }
    u64 file_size() const noexcept { return file_size_; }
    u32 version() const noexcept { return version_; }
    u32 alignment() const noexcept { return alignment_; }
    u64 tensor_data_offset() const noexcept { return tensor_data_offset_; }

    const std::unordered_map<std::string, GgufValue>& metadata() const noexcept {
        return metadata_;
    }
    const GgufValue* get_metadata(std::string_view key) const noexcept;

    const std::vector<GgufTensorInfo>& tensors() const noexcept { return tensors_; }
    const GgufTensorInfo* find_tensor(std::string_view name) const noexcept;

private:
    std::filesystem::path path_;
    u64 file_size_ = 0;
    u32 version_ = 0;
    u32 alignment_ = GGUF_DEFAULT_ALIGNMENT;
    u64 tensor_data_offset_ = 0;
    std::unordered_map<std::string, GgufValue> metadata_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;

    friend class GgufModelSet;
    friend struct GgufParserImpl;
};

class GgufModelSet {
public:
    static Result<GgufModelSet> open(const std::vector<std::filesystem::path>& shard_paths);

    std::size_t shard_count() const noexcept { return shards_.size(); }
    const std::vector<GgufFile>& shards() const noexcept { return shards_; }

    const std::vector<GgufTensorInfo>& tensors() const noexcept { return all_tensors_; }
    const GgufTensorInfo* find_tensor(std::string_view name) const noexcept;
    const GgufValue* get_metadata(std::string_view key) const noexcept;

private:
    std::vector<GgufFile> shards_;
    std::vector<GgufTensorInfo> all_tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
};

}  // namespace wininfer
