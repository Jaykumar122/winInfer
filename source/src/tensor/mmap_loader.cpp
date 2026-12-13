// Owner: Agent B (GGUF, Tensor and Quantization)

#include "wininfer/tensor/mmap_loader.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <utility>

namespace wininfer {

namespace {

std::string format_win32_error(DWORD err) {
    return "Win32 error code " + std::to_string(static_cast<u32>(err));
}

}  // namespace

MappedFile::~MappedFile() {
    close();
}

MappedFile::MappedFile(MappedFile&& other) noexcept
    : path_(std::move(other.path_)),
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      mapping_handle_(std::exchange(other.mapping_handle_, nullptr)),
      base_ptr_(std::exchange(other.base_ptr_, nullptr)),
      file_size_(std::exchange(other.file_size_, 0)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        file_handle_ = std::exchange(other.file_handle_, nullptr);
        mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
        base_ptr_ = std::exchange(other.base_ptr_, nullptr);
        file_size_ = std::exchange(other.file_size_, 0);
    }
    return *this;
}

void MappedFile::close() noexcept {
    if (base_ptr_ != nullptr) {
        ::UnmapViewOfFile(base_ptr_);
        base_ptr_ = nullptr;
    }
    if (mapping_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    file_size_ = 0;
}

Result<MappedFile> MappedFile::open_read_only(const std::filesystem::path& path) {
    HANDLE h_file = ::CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);

    if (h_file == INVALID_HANDLE_VALUE) {
        return Status::error(
            StatusCode::IoError,
            "CreateFileW failed for '" + path.string() + "': " + format_win32_error(::GetLastError()));
    }

    LARGE_INTEGER li_size{};
    if (!::GetFileSizeEx(h_file, &li_size)) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(h_file);
        return Status::error(
            StatusCode::IoError,
            "GetFileSizeEx failed for '" + path.string() + "': " + format_win32_error(err));
    }

    if (li_size.QuadPart <= 0) {
        ::CloseHandle(h_file);
        return Status::error(
            StatusCode::ParseError,
            "Cannot mmap empty file '" + path.string() + "'");
    }

    HANDLE h_map = ::CreateFileMappingW(
        h_file,
        nullptr,
        PAGE_READONLY,
        0,
        0,
        nullptr);

    if (h_map == nullptr) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(h_file);
        return Status::error(
            StatusCode::IoError,
            "CreateFileMappingW failed for '" + path.string() + "': " + format_win32_error(err));
    }

    void* view_ptr = ::MapViewOfFile(
        h_map,
        FILE_MAP_READ,
        0,
        0,
        0);

    if (view_ptr == nullptr) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(h_map);
        ::CloseHandle(h_file);
        return Status::error(
            StatusCode::IoError,
            "MapViewOfFile failed for '" + path.string() + "': " + format_win32_error(err));
    }

    MappedFile mf;
    mf.path_ = path;
    mf.file_handle_ = h_file;
    mf.mapping_handle_ = h_map;
    mf.base_ptr_ = static_cast<const u8*>(view_ptr);
    mf.file_size_ = static_cast<u64>(li_size.QuadPart);
    return mf;
}

Result<MappedTensorView> MappedFile::view(u64 offset, u64 byte_size, u32 shard_index) const {
    if (!is_open()) {
        return Status::error(StatusCode::InvalidArgument, "MappedFile is not open");
    }
    u64 end_offset = 0;
    if (!checked_add_u64(offset, byte_size, end_offset) || end_offset > file_size_) {
        return Status::error(
            StatusCode::BoundsError,
            "MappedFile::view out of bounds for '" + path_.string() + "'");
    }
    MappedTensorView v;
    v.data = base_ptr_ + offset;
    v.byte_size = byte_size;
    v.shard_index = shard_index;
    return v;
}

Result<MappedModelLoader> MappedModelLoader::open(
    const GgufModelSet& model_set,
    u64 memory_budget_bytes) {

    if (model_set.shard_count() == 0) {
        return Status::error(StatusCode::InvalidArgument, "Cannot mmap empty GgufModelSet");
    }

    MappedModelLoader loader;
    loader.memory_budget_bytes_ = memory_budget_bytes;
    loader.shards_.reserve(model_set.shard_count());

    for (const auto& shard_meta : model_set.shards()) {
        u64 next_total = 0;
        if (!checked_add_u64(loader.total_mapped_bytes_, shard_meta.file_size(), next_total)) {
            return Status::error(StatusCode::BoundsError, "Total mapped bytes overflow uint64");
        }
        if (memory_budget_bytes > 0 && next_total > memory_budget_bytes) {
            return Status::error(
                StatusCode::OutOfMemory,
                "Mapping GGUF shards exceeds configured memory budget");
        }

        Result<MappedFile> mf_res = MappedFile::open_read_only(shard_meta.path());
        if (!mf_res) {
            return mf_res.status();
        }
        if (mf_res.value().size() != shard_meta.file_size()) {
            return Status::error(
                StatusCode::IntegrityError,
                "Mapped file size mismatch with parsed GGUF header: " + shard_meta.path().string());
        }
        loader.total_mapped_bytes_ = next_total;
        loader.shards_.push_back(std::move(mf_res.value()));
    }

    return loader;
}

Result<MappedTensorView> MappedModelLoader::get_tensor_view(const GgufTensorInfo& info) const {
    if (info.shard_index >= shards_.size()) {
        return Status::error(
            StatusCode::BoundsError,
            "Tensor shard_index out of range: " + info.name);
    }
    return shards_[info.shard_index].view(info.absolute_offset, info.byte_size, info.shard_index);
}

}  // namespace wininfer
