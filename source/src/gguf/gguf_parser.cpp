// Owner: Agent B (GGUF, Tensor and Quantization)

#include "wininfer/gguf/gguf_parser.hpp"
#include "wininfer/quant/quant_types.hpp"

#include <cstring>
#include <fstream>
#include <limits>

namespace wininfer {

namespace {

inline constexpr u64 kMaxStringBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB sanity cap
inline constexpr u32 kMaxArrayDepth  = 16u;

class ByteSource {
public:
    virtual ~ByteSource() = default;
    virtual u64 total_size() const noexcept = 0;
    virtual u64 position() const noexcept = 0;
    virtual u64 remaining() const noexcept {
        return total_size() - position();
    }
    virtual Status read_bytes(void* dst, u64 count) = 0;

    template <typename T>
    Status read_pod(T& out) {
        return read_bytes(&out, sizeof(T));
    }
};

class MemoryByteSource final : public ByteSource {
public:
    MemoryByteSource(const u8* data, u64 size) : data_(data), size_(size) {}

    u64 total_size() const noexcept override { return size_; }
    u64 position() const noexcept override { return pos_; }

    Status read_bytes(void* dst, u64 count) override {
        if (count > remaining()) {
            return Status::error(StatusCode::ParseError, "Unexpected end of GGUF memory buffer");
        }
        if (count > 0) {
            std::memcpy(dst, data_ + pos_, static_cast<std::size_t>(count));
            pos_ += count;
        }
        return Status::ok();
    }

private:
    const u8* data_ = nullptr;
    u64 size_ = 0;
    u64 pos_ = 0;
};

class FileByteSource final : public ByteSource {
public:
    FileByteSource(std::ifstream stream, u64 file_size)
        : stream_(std::move(stream)), size_(file_size) {}

    u64 total_size() const noexcept override { return size_; }
    u64 position() const noexcept override { return pos_; }

    Status read_bytes(void* dst, u64 count) override {
        if (count > remaining()) {
            return Status::error(StatusCode::ParseError, "Unexpected end of GGUF file");
        }
        if (count > 0) {
            if (count > static_cast<u64>((std::numeric_limits<std::streamsize>::max)())) {
                return Status::error(StatusCode::BoundsError, "Read count exceeds streamsize");
            }
            stream_.read(static_cast<char*>(dst), static_cast<std::streamsize>(count));
            if (!stream_) {
                return Status::error(StatusCode::IoError, "Failed reading from GGUF file");
            }
            pos_ += count;
        }
        return Status::ok();
    }

private:
    std::ifstream stream_;
    u64 size_ = 0;
    u64 pos_ = 0;
};

Status read_gguf_string(ByteSource& src, std::string& out) {
    u64 len = 0;
    Status st = src.read_pod(len);
    if (!st) {
        return st;
    }
    if (len > kMaxStringBytes) {
        return Status::error(StatusCode::BoundsError, "GGUF string length exceeds safety limit");
    }
    if (len > src.remaining()) {
        return Status::error(StatusCode::ParseError, "GGUF string length exceeds remaining bytes");
    }
    out.resize(static_cast<std::size_t>(len));
    if (len > 0) {
        st = src.read_bytes(out.data(), len);
        if (!st) {
            return st;
        }
    }
    return Status::ok();
}

Status read_gguf_value_with_type(
    ByteSource& src,
    GgufValueType type,
    u32 depth,
    GgufValue& out) {

    out.type = type;
    switch (type) {
        case GgufValueType::Uint8: {
            u8 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Int8: {
            i8 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Uint16: {
            u16 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Int16: {
            i16 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Uint32: {
            u32 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Int32: {
            i32 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Float32: {
            f32 v = 0.0f;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Bool: {
            u8 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = (v != 0);
            return Status::ok();
        }
        case GgufValueType::String: {
            std::string s;
            Status st = read_gguf_string(src, s);
            if (!st) return st;
            out.data = std::move(s);
            return Status::ok();
        }
        case GgufValueType::Array: {
            if (depth >= kMaxArrayDepth) {
                return Status::error(StatusCode::ParseError, "GGUF array nesting exceeds max depth");
            }
            u32 elem_type_raw = 0;
            Status st = src.read_pod(elem_type_raw);
            if (!st) return st;
            if (elem_type_raw > static_cast<u32>(GgufValueType::Float64)) {
                return Status::error(StatusCode::ParseError, "Invalid GGUF array element type");
            }
            const auto elem_type = static_cast<GgufValueType>(elem_type_raw);

            u64 count = 0;
            st = src.read_pod(count);
            if (!st) return st;

            if (count > src.remaining()) {
                return Status::error(StatusCode::ParseError, "GGUF array count exceeds remaining bytes");
            }

            auto arr = std::make_shared<GgufArray>();
            arr->elem_type = elem_type;
            arr->elements.resize(static_cast<std::size_t>(count));
            for (u64 i = 0; i < count; ++i) {
                st = read_gguf_value_with_type(src, elem_type, depth + 1, arr->elements[static_cast<std::size_t>(i)]);
                if (!st) return st;
            }
            out.data = std::move(arr);
            return Status::ok();
        }
        case GgufValueType::Uint64: {
            u64 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Int64: {
            i64 v = 0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        case GgufValueType::Float64: {
            f64 v = 0.0;
            Status st = src.read_pod(v);
            if (!st) return st;
            out.data = v;
            return Status::ok();
        }
        default:
            return Status::error(StatusCode::ParseError, "Invalid GGUF metadata value type");
    }
}

bool align_up_u64(u64 value, u32 alignment, u64& out) noexcept {
    if (alignment == 0) {
        return false;
    }
    const u64 mask = static_cast<u64>(alignment) - 1u;
    u64 tmp = 0;
    if (!checked_add_u64(value, mask, tmp)) {
        return false;
    }
    out = tmp & ~mask;
    return true;
}

}  // namespace

struct GgufParserImpl {
    static Result<GgufFile> parse_source(ByteSource& src, const std::filesystem::path& path) {
    if (src.total_size() < 24) {
        return Status::error(StatusCode::ParseError, "GGUF file too small for header");
    }

    u32 magic = 0;
    u32 version = 0;
    u64 tensor_count = 0;
    u64 kv_count = 0;

    Status st = src.read_pod(magic);
    if (!st) return st;
    if (magic != GGUF_MAGIC) {
        return Status::error(StatusCode::ParseError, "Invalid GGUF magic header");
    }

    st = src.read_pod(version);
    if (!st) return st;
    if (version != GGUF_VERSION_2 && version != GGUF_VERSION_3) {
        return Status::error(
            StatusCode::UnsupportedFormat,
            "Unsupported GGUF version: " + std::to_string(version));
    }

    st = src.read_pod(tensor_count);
    if (!st) return st;
    st = src.read_pod(kv_count);
    if (!st) return st;

    if (kv_count > src.remaining()) {
        return Status::error(StatusCode::ParseError, "GGUF kv_count exceeds remaining file size");
    }
    if (tensor_count > src.remaining()) {
        return Status::error(StatusCode::ParseError, "GGUF tensor_count exceeds remaining file size");
    }

    GgufFile file;
    file.path_ = path;
    file.file_size_ = src.total_size();
    file.version_ = version;
    file.alignment_ = GGUF_DEFAULT_ALIGNMENT;
    file.metadata_.reserve(static_cast<std::size_t>(kv_count));

    for (u64 i = 0; i < kv_count; ++i) {
        std::string key;
        st = read_gguf_string(src, key);
        if (!st) return st;

        u32 val_type_raw = 0;
        st = src.read_pod(val_type_raw);
        if (!st) return st;
        if (val_type_raw > static_cast<u32>(GgufValueType::Float64)) {
            return Status::error(StatusCode::ParseError, "Invalid GGUF metadata value type");
        }

        GgufValue val;
        st = read_gguf_value_with_type(src, static_cast<GgufValueType>(val_type_raw), 0, val);
        if (!st) return st;

        file.metadata_[std::move(key)] = std::move(val);
    }

    if (const GgufValue* align_val = file.get_metadata("general.alignment")) {
        const auto align_u64 = align_val->as_uint();
        if (!align_u64.has_value() || *align_u64 == 0 ||
            *align_u64 > static_cast<u64>((std::numeric_limits<u32>::max)()) ||
            ((*align_u64 & (*align_u64 - 1)) != 0)) {
            return Status::error(StatusCode::ParseError, "Invalid general.alignment in GGUF metadata");
        }
        file.alignment_ = static_cast<u32>(*align_u64);
    }

    file.tensors_.reserve(static_cast<std::size_t>(tensor_count));
    file.tensor_index_.reserve(static_cast<std::size_t>(tensor_count));

    for (u64 i = 0; i < tensor_count; ++i) {
        GgufTensorInfo info;
        st = read_gguf_string(src, info.name);
        if (!st) return st;
        if (info.name.empty()) {
            return Status::error(StatusCode::ParseError, "Empty tensor name in GGUF directory");
        }

        st = src.read_pod(info.n_dims);
        if (!st) return st;
        if (info.n_dims == 0 || info.n_dims > 4) {
            return Status::error(StatusCode::ParseError, "Invalid tensor n_dims in GGUF");
        }

        for (u32 d = 0; d < info.n_dims; ++d) {
            st = src.read_pod(info.dims[d]);
            if (!st) return st;
            if (info.dims[d] == 0) {
                return Status::error(StatusCode::ParseError, "Zero-sized tensor dimension in GGUF");
            }
        }

        u32 type_raw = 0;
        st = src.read_pod(type_raw);
        if (!st) return st;
        info.type = static_cast<GGMLType>(type_raw);

        st = src.read_pod(info.relative_offset);
        if (!st) return st;

        u64 n_elem = 0;
        if (!info.n_elements(n_elem)) {
            return Status::error(StatusCode::BoundsError, "Tensor element count overflows uint64");
        }

        const Result<u64> nbytes_res = tensor_nbytes(info.type, n_elem);
        if (!nbytes_res) {
            return nbytes_res.status();
        }
        info.byte_size = nbytes_res.value();

        if (file.tensor_index_.contains(info.name)) {
            return Status::error(
                StatusCode::IntegrityError,
                "Duplicate tensor name in GGUF: " + info.name);
        }

        const std::size_t idx = file.tensors_.size();
        file.tensor_index_.emplace(info.name, idx);
        file.tensors_.push_back(std::move(info));
    }

    u64 data_offset = 0;
    if (!align_up_u64(src.position(), file.alignment_, data_offset)) {
        return Status::error(StatusCode::BoundsError, "GGUF tensor_data_offset overflows uint64");
    }
    if (data_offset > file.file_size_) {
        return Status::error(StatusCode::BoundsError, "GGUF tensor_data_offset exceeds file size");
    }
    file.tensor_data_offset_ = data_offset;

    for (auto& t : file.tensors_) {
        if ((t.relative_offset % file.alignment_) != 0) {
            return Status::error(
                StatusCode::IntegrityError,
                "Tensor offset is not aligned to general.alignment: " + t.name);
        }
        if (!checked_add_u64(file.tensor_data_offset_, t.relative_offset, t.absolute_offset)) {
            return Status::error(StatusCode::BoundsError, "Tensor absolute offset overflows uint64");
        }
        u64 end_offset = 0;
        if (!checked_add_u64(t.absolute_offset, t.byte_size, end_offset) ||
            end_offset > file.file_size_) {
            return Status::error(
                StatusCode::BoundsError,
                "Tensor data extends past end of GGUF file: " + t.name);
        }
    }

    return file;
    }
};

Result<GgufFile> GgufFile::parse_file(const std::filesystem::path& path) {
    std::error_code ec;
    const u64 fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(
            StatusCode::IoError,
            "Failed to stat GGUF file '" + path.string() + "': " + ec.message());
    }

    std::ifstream stream(path, std::ios::binary);
    if (!stream.is_open()) {
        return Status::error(
            StatusCode::IoError,
            "Failed to open GGUF file '" + path.string() + "'");
    }

    FileByteSource source(std::move(stream), fsize);
    return GgufParserImpl::parse_source(source, path);
}

Result<GgufFile> GgufFile::parse_memory(
    const u8* data,
    u64 size,
    const std::string& source_name) {
    if (data == nullptr && size > 0) {
        return Status::error(StatusCode::InvalidArgument, "Null buffer passed to GgufFile::parse_memory");
    }
    MemoryByteSource source(data, size);
    return GgufParserImpl::parse_source(source, std::filesystem::path(source_name));
}

const GgufValue* GgufFile::get_metadata(std::string_view key) const noexcept {
    const auto it = metadata_.find(std::string(key));
    if (it == metadata_.end()) {
        return nullptr;
    }
    return &it->second;
}

const GgufTensorInfo* GgufFile::find_tensor(std::string_view name) const noexcept {
    const auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &tensors_[it->second];
}

Result<GgufModelSet> GgufModelSet::open(const std::vector<std::filesystem::path>& shard_paths) {
    if (shard_paths.empty()) {
        return Status::error(StatusCode::InvalidArgument, "No GGUF shard paths provided");
    }

    GgufModelSet set;
    set.shards_.reserve(shard_paths.size());

    for (std::size_t i = 0; i < shard_paths.size(); ++i) {
        Result<GgufFile> res = GgufFile::parse_file(shard_paths[i]);
        if (!res) {
            return res.status();
        }
        GgufFile& shard = res.value();
        for (auto& t : shard.tensors_) {
            if (set.tensor_index_.contains(t.name)) {
                return Status::error(
                    StatusCode::IntegrityError,
                    "Duplicate tensor across GGUF shards: " + t.name);
            }
            t.shard_index = static_cast<u32>(i);
            const std::size_t idx = set.all_tensors_.size();
            set.tensor_index_.emplace(t.name, idx);
            set.all_tensors_.push_back(t);
        }
        set.shards_.push_back(std::move(shard));
    }

    return set;
}

const GgufTensorInfo* GgufModelSet::find_tensor(std::string_view name) const noexcept {
    const auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) {
        return nullptr;
    }
    return &all_tensors_[it->second];
}

const GgufValue* GgufModelSet::get_metadata(std::string_view key) const noexcept {
    for (const auto& shard : shards_) {
        if (const GgufValue* val = shard.get_metadata(key)) {
            return val;
        }
    }
    return nullptr;
}

}  // namespace wininfer
