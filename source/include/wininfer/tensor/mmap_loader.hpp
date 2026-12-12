#pragma once
// Owner: Agent B (GGUF, Tensor and Quantization)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/gguf/gguf_types.hpp"

#include <cstddef>
#include <filesystem>
#include <vector>

namespace wininfer {

struct MappedTensorView {
    const u8* data = nullptr;
    u64 byte_size = 0;
    u32 shard_index = 0;

    bool valid() const noexcept { return data != nullptr; }
};

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    static Result<MappedFile> open_read_only(const std::filesystem::path& path);

    void close() noexcept;

    bool is_open() const noexcept { return base_ptr_ != nullptr; }
    const u8* data() const noexcept { return base_ptr_; }
    u64 size() const noexcept { return file_size_; }
    const std::filesystem::path& path() const noexcept { return path_; }

    Result<MappedTensorView> view(u64 offset, u64 byte_size, u32 shard_index = 0) const;

private:
    std::filesystem::path path_;
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
    const u8* base_ptr_ = nullptr;
    u64 file_size_ = 0;
};

class MappedModelLoader {
public:
    static Result<MappedModelLoader> open(
        const GgufModelSet& model_set,
        u64 memory_budget_bytes = 0);

    std::size_t shard_count() const noexcept { return shards_.size(); }
    u64 total_mapped_bytes() const noexcept { return total_mapped_bytes_; }
    u64 memory_budget_bytes() const noexcept { return memory_budget_bytes_; }

    Result<MappedTensorView> get_tensor_view(const GgufTensorInfo& info) const;

private:
    std::vector<MappedFile> shards_;
    u64 total_mapped_bytes_ = 0;
    u64 memory_budget_bytes_ = 0;
};

}  // namespace wininfer
