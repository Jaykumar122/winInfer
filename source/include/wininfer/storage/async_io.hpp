#pragma once
// Owner: Agent E (HyperCache and Storage)
// Windows Native Overlapped I/O + IOCP Async Engine & SSD Benchmark Helper

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace wininfer::storage {

using FileHandleId = u64;

enum class IoOpType : u8 {
    Read = 0,
    Write = 1
};

struct IoCompletion {
    u64 request_id = 0;
    IoOpType op_type = IoOpType::Read;
    Status status = Status::ok();
    u32 bytes_transferred = 0;
    u64 latency_us = 0;
    bool cancelled = false;
};

using IoCallback = std::function<void(const IoCompletion&)>;

struct AsyncIoConfig {
    u32 max_queue_depth = 64;
    u32 worker_threads = 1;
};

struct AsyncIoStats {
    u64 submitted = 0;
    u64 completed = 0;
    u64 cancelled = 0;
    u64 failed = 0;
    u64 bytes_read = 0;
    u64 bytes_written = 0;
    u32 current_in_flight = 0;
    u32 peak_in_flight = 0;
};

class AsyncIoEngine {
public:
    AsyncIoEngine();
    ~AsyncIoEngine();

    AsyncIoEngine(const AsyncIoEngine&) = delete;
    AsyncIoEngine& operator=(const AsyncIoEngine&) = delete;

    Status initialize(const AsyncIoConfig& config = {});
    void shutdown();
    bool is_initialized() const noexcept;

    Result<FileHandleId> open_file(const std::filesystem::path& path,
                                   bool write_access,
                                   bool create_if_missing = false,
                                   bool unbuffered_direct = false);
    Status close_file(FileHandleId handle);
    Status flush_file(FileHandleId handle);
    Result<u64> file_size(FileHandleId handle) const;

    // Submits an asynchronous read/write. Blocks if in-flight requests == max_queue_depth.
    Result<u64> submit_read(FileHandleId handle, u64 offset, void* buffer, u32 size,
                            IoCallback callback = nullptr);
    Result<u64> submit_write(FileHandleId handle, u64 offset, const void* buffer, u32 size,
                             IoCallback callback = nullptr);

    // Non-blocking submit: returns BoundsError if queue is full.
    Result<u64> try_submit_read(FileHandleId handle, u64 offset, void* buffer, u32 size,
                                IoCallback callback = nullptr);
    Result<u64> try_submit_write(FileHandleId handle, u64 offset, const void* buffer, u32 size,
                                 IoCallback callback = nullptr);

    Result<IoCompletion> wait(u64 request_id);
    Status cancel(u64 request_id);
    Status cancel_all();
    void drain();

    AsyncIoStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct IoBenchConfig {
    std::filesystem::path directory = R"(D:\WinInfer\cache\hypercache)";
    u32 block_size = 65536;
    u32 queue_depth = 1;
    u64 total_bytes = 16ULL * 1024ULL * 1024ULL;
    bool sequential = true;
    bool write_mode = false;
    bool use_iocp = true;
    bool unbuffered = false;
};

struct IoBenchResult {
    IoBenchConfig config;
    u64 bytes_processed = 0;
    u64 operations = 0;
    f64 elapsed_ms = 0.0;
    f64 throughput_mb_s = 0.0;
    f64 avg_latency_us = 0.0;
    f64 p99_latency_us = 0.0;
};

// Runs a synchronous/buffered or IOCP overlapped SSD benchmark in the target directory.
Result<IoBenchResult> run_ssd_benchmark(const IoBenchConfig& config);

}  // namespace wininfer::storage
