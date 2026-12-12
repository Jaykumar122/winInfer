// Owner: Agent E (HyperCache and Storage)
// Windows Native Overlapped I/O + IOCP Async Engine & SSD Benchmark Helper

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "wininfer/storage/async_io.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <malloc.h>
#include <random>
#include <thread>

namespace wininfer::storage {

namespace {

constexpr ULONG_PTR kShutdownCompletionKey = 0xFFFFFFFFFFFFFFFFULL;

std::string format_win32_error(DWORD err) {
    if (err == 0) {
        return "Success";
    }
    LPSTR buf = nullptr;
    DWORD len = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf), 0, nullptr);
    std::string msg = "Win32 error " + std::to_string(err);
    if (len > 0 && buf != nullptr) {
        std::string text(buf, len);
        while (!text.empty() && (text.back() == '\r' || text.back() == '\n' || text.back() == ' ')) {
            text.pop_back();
        }
        msg += ": " + text;
    }
    if (buf != nullptr) {
        LocalFree(buf);
    }
    return msg;
}

u64 now_us() noexcept {
    using clock = std::chrono::steady_clock;
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count());
}

struct PendingOp {
    OVERLAPPED overlapped{};
    u64 request_id = 0;
    FileHandleId file_id = 0;
    HANDLE file_handle = INVALID_HANDLE_VALUE;
    IoOpType op_type = IoOpType::Read;
    u64 submit_time_us = 0;
    IoCallback callback;
    bool completed = false;
    bool cancel_requested = false;
    IoCompletion result;
};

}  // namespace

struct AsyncIoEngine::Impl {
    AsyncIoConfig config{};
    HANDLE iocp_port = nullptr;
    bool initialized = false;
    bool shutting_down = false;

    mutable std::mutex mutex;
    std::condition_variable queue_cv;
    std::condition_variable completion_cv;

    u64 next_file_id = 1;
    u64 next_request_id = 1;

    struct OpenFileEntry {
        HANDLE handle = INVALID_HANDLE_VALUE;
        bool unbuffered = false;
    };
    std::unordered_map<FileHandleId, OpenFileEntry> open_files;
    std::unordered_map<u64, std::shared_ptr<PendingOp>> in_flight_ops;
    std::unordered_map<u64, IoCompletion> completed_results;
    std::deque<u64> completed_order;

    std::vector<std::thread> workers;

    AsyncIoStats stats_data{};

    void worker_loop() {
        for (;;) {
            DWORD bytes_transferred = 0;
            ULONG_PTR completion_key = 0;
            LPOVERLAPPED overlapped = nullptr;

            BOOL ok = GetQueuedCompletionStatus(
                iocp_port, &bytes_transferred, &completion_key, &overlapped, INFINITE);

            if (completion_key == kShutdownCompletionKey && overlapped == nullptr) {
                break;
            }

            if (overlapped == nullptr) {
                continue;
            }

            // OVERLAPPED is the first member of PendingOp.
            auto* raw_op = reinterpret_cast<PendingOp*>(overlapped);
            const u64 finish_us = now_us();

            std::shared_ptr<PendingOp> op;
            IoCallback cb;
            IoCompletion completion;

            {
                std::lock_guard<std::mutex> lock(mutex);
                auto it = in_flight_ops.find(raw_op->request_id);
                if (it == in_flight_ops.end()) {
                    continue;
                }
                op = it->second;
                in_flight_ops.erase(it);

                DWORD err = ok ? ERROR_SUCCESS : GetLastError();
                completion.request_id = op->request_id;
                completion.op_type = op->op_type;
                completion.bytes_transferred = static_cast<u32>(bytes_transferred);
                completion.latency_us = (finish_us >= op->submit_time_us)
                                            ? (finish_us - op->submit_time_us)
                                            : 0;

                if (err == ERROR_OPERATION_ABORTED || (!ok && op->cancel_requested)) {
                    completion.cancelled = true;
                    completion.status = Status::error(StatusCode::IoError, "I/O operation cancelled");
                    ++stats_data.cancelled;
                } else if (!ok) {
                    completion.cancelled = false;
                    completion.status = Status::error(StatusCode::IoError, format_win32_error(err));
                    ++stats_data.failed;
                } else {
                    completion.cancelled = false;
                    completion.status = Status::ok();
                    ++stats_data.completed;
                    if (op->op_type == IoOpType::Read) {
                        stats_data.bytes_read += bytes_transferred;
                    } else {
                        stats_data.bytes_written += bytes_transferred;
                    }
                }

                op->completed = true;
                op->result = completion;
                cb = std::move(op->callback);

                if (stats_data.current_in_flight > 0) {
                    --stats_data.current_in_flight;
                }

                // Retain completion for wait() callers, bounded to avoid unbounded growth.
                completed_results.emplace(completion.request_id, completion);
                completed_order.push_back(completion.request_id);
                while (completed_order.size() > 4096) {
                    const u64 old_id = completed_order.front();
                    completed_order.pop_front();
                    completed_results.erase(old_id);
                }

                queue_cv.notify_all();
                completion_cv.notify_all();
            }

            if (cb) {
                cb(completion);
            }
        }
    }

    Result<u64> submit_internal(FileHandleId file_id, IoOpType op_type, u64 offset,
                                void* buffer, u32 size, IoCallback callback, bool block_if_full) {
        if (!initialized) {
            return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
        }
        if (buffer == nullptr && size > 0) {
            return Status::error(StatusCode::InvalidArgument, "Null buffer with non-zero size");
        }

        std::shared_ptr<PendingOp> op;
        HANDLE file_handle = INVALID_HANDLE_VALUE;

        {
            std::unique_lock<std::mutex> lock(mutex);
            if (shutting_down) {
                return Status::error(StatusCode::IoError, "AsyncIoEngine is shutting down");
            }

            auto file_it = open_files.find(file_id);
            if (file_it == open_files.end()) {
                return Status::error(StatusCode::InvalidArgument, "Invalid FileHandleId");
            }
            file_handle = file_it->second.handle;

            if (in_flight_ops.size() >= config.max_queue_depth) {
                if (!block_if_full) {
                    return Status::error(StatusCode::BoundsError, "Async I/O queue depth limit reached");
                }
                queue_cv.wait(lock, [this]() {
                    return shutting_down || in_flight_ops.size() < config.max_queue_depth;
                });
                if (shutting_down) {
                    return Status::error(StatusCode::IoError, "AsyncIoEngine is shutting down");
                }
                file_it = open_files.find(file_id);
                if (file_it == open_files.end()) {
                    return Status::error(StatusCode::InvalidArgument, "File closed while waiting to submit");
                }
                file_handle = file_it->second.handle;
            }

            op = std::make_shared<PendingOp>();
            op->request_id = next_request_id++;
            op->file_id = file_id;
            op->file_handle = file_handle;
            op->op_type = op_type;
            op->submit_time_us = now_us();
            op->callback = std::move(callback);
            std::memset(&op->overlapped, 0, sizeof(OVERLAPPED));
            op->overlapped.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
            op->overlapped.OffsetHigh = static_cast<DWORD>((offset >> 32) & 0xFFFFFFFFULL);

            in_flight_ops.emplace(op->request_id, op);
            ++stats_data.submitted;
            ++stats_data.current_in_flight;
            if (stats_data.current_in_flight > stats_data.peak_in_flight) {
                stats_data.peak_in_flight = stats_data.current_in_flight;
            }
        }

        DWORD bytes = 0;
        BOOL issued = FALSE;
        if (op_type == IoOpType::Read) {
            issued = ReadFile(file_handle, buffer, size, &bytes, &op->overlapped);
        } else {
            issued = WriteFile(file_handle, buffer, size, &bytes, &op->overlapped);
        }

        if (!issued) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lock(mutex);
                in_flight_ops.erase(op->request_id);
                if (stats_data.current_in_flight > 0) {
                    --stats_data.current_in_flight;
                }
                ++stats_data.failed;
                queue_cv.notify_all();
                completion_cv.notify_all();
                return Status::error(StatusCode::IoError, format_win32_error(err));
            }
        }

        return op->request_id;
    }
};

AsyncIoEngine::AsyncIoEngine() = default;

AsyncIoEngine::~AsyncIoEngine() {
    shutdown();
}

Status AsyncIoEngine::initialize(const AsyncIoConfig& config) {
    if (impl_ && impl_->initialized) {
        return Status::ok();
    }
    if (config.max_queue_depth == 0 || config.worker_threads == 0) {
        return Status::error(StatusCode::InvalidArgument, "max_queue_depth and worker_threads must be > 0");
    }

    auto impl = std::make_unique<Impl>();
    impl->config = config;
    impl->iocp_port = CreateIoCompletionPort(
        INVALID_HANDLE_VALUE, nullptr, 0, static_cast<DWORD>(config.worker_threads));
    if (impl->iocp_port == nullptr) {
        return Status::error(StatusCode::IoError,
                             "CreateIoCompletionPort failed: " + format_win32_error(GetLastError()));
    }

    impl->initialized = true;
    for (u32 i = 0; i < config.worker_threads; ++i) {
        impl->workers.emplace_back([raw = impl.get()]() { raw->worker_loop(); });
    }

    impl_ = std::move(impl);
    return Status::ok();
}

void AsyncIoEngine::shutdown() {
    if (!impl_ || !impl_->initialized) {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->shutting_down = true;
        for (auto& [req_id, op] : impl_->in_flight_ops) {
            op->cancel_requested = true;
            CancelIoEx(op->file_handle, &op->overlapped);
        }
        impl_->queue_cv.notify_all();
    }

    drain();

    for (size_t i = 0; i < impl_->workers.size(); ++i) {
        PostQueuedCompletionStatus(impl_->iocp_port, 0, kShutdownCompletionKey, nullptr);
    }

    for (auto& w : impl_->workers) {
        if (w.joinable()) {
            w.join();
        }
    }
    impl_->workers.clear();

    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        for (auto& [id, entry] : impl_->open_files) {
            if (entry.handle != INVALID_HANDLE_VALUE) {
                CloseHandle(entry.handle);
            }
        }
        impl_->open_files.clear();
    }

    if (impl_->iocp_port != nullptr) {
        CloseHandle(impl_->iocp_port);
        impl_->iocp_port = nullptr;
    }

    impl_->initialized = false;
}

bool AsyncIoEngine::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

Result<FileHandleId> AsyncIoEngine::open_file(const std::filesystem::path& path,
                                              bool write_access,
                                              bool create_if_missing,
                                              bool unbuffered_direct) {
    if (!is_initialized()) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }

    if (create_if_missing && path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    const DWORD access = write_access ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
    const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE;
    const DWORD disp = create_if_missing ? OPEN_ALWAYS : OPEN_EXISTING;
    DWORD flags = FILE_FLAG_OVERLAPPED;
    if (unbuffered_direct) {
        flags |= FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH;
    }

    HANDLE h = CreateFileW(path.c_str(), access, share, nullptr, disp, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return Status::error(StatusCode::IoError,
                             "CreateFileW failed for " + path.string() + ": " +
                                 format_win32_error(GetLastError()));
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    const FileHandleId id = impl_->next_file_id++;

    HANDLE port = CreateIoCompletionPort(h, impl_->iocp_port, static_cast<ULONG_PTR>(id), 0);
    if (port == nullptr) {
        DWORD err = GetLastError();
        CloseHandle(h);
        return Status::error(StatusCode::IoError,
                             "Associate IOCP failed: " + format_win32_error(err));
    }

    impl_->open_files.emplace(id, Impl::OpenFileEntry{h, unbuffered_direct});
    return id;
}

Status AsyncIoEngine::close_file(FileHandleId handle) {
    if (!is_initialized()) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }

    HANDLE win_handle = INVALID_HANDLE_VALUE;
    {
        std::unique_lock<std::mutex> lock(impl_->mutex);
        auto it = impl_->open_files.find(handle);
        if (it == impl_->open_files.end()) {
            return Status::error(StatusCode::InvalidArgument, "Unknown FileHandleId");
        }
        win_handle = it->second.handle;

        // Wait for any in-flight operations on this file to finish before closing handle.
        impl_->completion_cv.wait(lock, [this, handle]() {
            for (const auto& [req_id, op] : impl_->in_flight_ops) {
                if (op->file_id == handle) {
                    return false;
                }
            }
            return true;
        });

        impl_->open_files.erase(it);
    }

    if (win_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(win_handle);
    }
    return Status::ok();
}

Status AsyncIoEngine::flush_file(FileHandleId handle) {
    if (!is_initialized()) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }
    HANDLE win_handle = INVALID_HANDLE_VALUE;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        auto it = impl_->open_files.find(handle);
        if (it == impl_->open_files.end()) {
            return Status::error(StatusCode::InvalidArgument, "Unknown FileHandleId");
        }
        win_handle = it->second.handle;
    }
    if (!FlushFileBuffers(win_handle)) {
        return Status::error(StatusCode::IoError,
                             "FlushFileBuffers failed: " + format_win32_error(GetLastError()));
    }
    return Status::ok();
}

Result<u64> AsyncIoEngine::file_size(FileHandleId handle) const {
    if (!is_initialized()) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }
    HANDLE win_handle = INVALID_HANDLE_VALUE;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        auto it = impl_->open_files.find(handle);
        if (it == impl_->open_files.end()) {
            return Status::error(StatusCode::InvalidArgument, "Unknown FileHandleId");
        }
        win_handle = it->second.handle;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(win_handle, &sz)) {
        return Status::error(StatusCode::IoError,
                             "GetFileSizeEx failed: " + format_win32_error(GetLastError()));
    }
    return static_cast<u64>(sz.QuadPart);
}

Result<u64> AsyncIoEngine::submit_read(FileHandleId handle, u64 offset, void* buffer, u32 size,
                                       IoCallback callback) {
    if (!impl_) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }
    return impl_->submit_internal(handle, IoOpType::Read, offset, buffer, size, std::move(callback), true);
}

Result<u64> AsyncIoEngine::submit_write(FileHandleId handle, u64 offset, const void* buffer, u32 size,
                                        IoCallback callback) {
    if (!impl_) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }
    return impl_->submit_internal(handle, IoOpType::Write, offset,
                                  const_cast<void*>(buffer), size, std::move(callback), true);
}

Result<u64> AsyncIoEngine::try_submit_read(FileHandleId handle, u64 offset, void* buffer, u32 size,
                                           IoCallback callback) {
    if (!impl_) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }
    return impl_->submit_internal(handle, IoOpType::Read, offset, buffer, size, std::move(callback), false);
}

Result<u64> AsyncIoEngine::try_submit_write(FileHandleId handle, u64 offset, const void* buffer, u32 size,
                                            IoCallback callback) {
    if (!impl_) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }
    return impl_->submit_internal(handle, IoOpType::Write, offset,
                                  const_cast<void*>(buffer), size, std::move(callback), false);
}

Result<IoCompletion> AsyncIoEngine::wait(u64 request_id) {
    if (!is_initialized()) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }

    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->completion_cv.wait(lock, [this, request_id]() {
        return impl_->completed_results.find(request_id) != impl_->completed_results.end() ||
               impl_->in_flight_ops.find(request_id) == impl_->in_flight_ops.end();
    });

    auto it = impl_->completed_results.find(request_id);
    if (it == impl_->completed_results.end()) {
        return Status::error(StatusCode::InvalidArgument, "Unknown or evicted request_id");
    }
    IoCompletion res = it->second;
    impl_->completed_results.erase(it);
    return res;
}

Status AsyncIoEngine::cancel(u64 request_id) {
    if (!is_initialized()) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->in_flight_ops.find(request_id);
    if (it == impl_->in_flight_ops.end()) {
        return Status::ok();
    }
    it->second->cancel_requested = true;
    if (!CancelIoEx(it->second->file_handle, &it->second->overlapped)) {
        DWORD err = GetLastError();
        if (err != ERROR_NOT_FOUND) {
            return Status::error(StatusCode::IoError, "CancelIoEx failed: " + format_win32_error(err));
        }
    }
    return Status::ok();
}

Status AsyncIoEngine::cancel_all() {
    if (!is_initialized()) {
        return Status::error(StatusCode::InternalError, "AsyncIoEngine is not initialized");
    }

    std::lock_guard<std::mutex> lock(impl_->mutex);
    for (auto& [req_id, op] : impl_->in_flight_ops) {
        op->cancel_requested = true;
        CancelIoEx(op->file_handle, &op->overlapped);
    }
    return Status::ok();
}

void AsyncIoEngine::drain() {
    if (!impl_) {
        return;
    }
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->completion_cv.wait(lock, [this]() {
        return impl_->in_flight_ops.empty();
    });
}

AsyncIoStats AsyncIoEngine::stats() const {
    if (!impl_) {
        return {};
    }
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->stats_data;
}

Result<IoBenchResult> run_ssd_benchmark(const IoBenchConfig& config) {
    if (config.block_size == 0 || config.queue_depth == 0 || config.total_bytes < config.block_size) {
        return Status::error(StatusCode::InvalidArgument, "Invalid benchmark configuration");
    }

    std::error_code ec;
    std::filesystem::create_directories(config.directory, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "Failed to create benchmark dir: " + ec.message());
    }

    const std::filesystem::path bench_file = config.directory / "wininfer_ssd_bench.tmp";
    const u64 num_ops = config.total_bytes / config.block_size;
    const u64 file_bytes = num_ops * static_cast<u64>(config.block_size);

    // Pre-create / populate the benchmark file with deterministic data.
    {
        HANDLE h = CreateFileW(bench_file.c_str(), GENERIC_WRITE, 0, nullptr,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            return Status::error(StatusCode::IoError,
                                 "Failed to create bench file: " + format_win32_error(GetLastError()));
        }

        std::vector<u8> init_buf(std::min<u64>(file_bytes, 1024ULL * 1024ULL), 0xA5);
        u64 remaining = file_bytes;
        while (remaining > 0) {
            const DWORD chunk = static_cast<DWORD>(std::min<u64>(remaining, init_buf.size()));
            DWORD written = 0;
            if (!WriteFile(h, init_buf.data(), chunk, &written, nullptr) || written != chunk) {
                DWORD err = GetLastError();
                CloseHandle(h);
                return Status::error(StatusCode::IoError,
                                     "Failed to populate bench file: " + format_win32_error(err));
            }
            remaining -= chunk;
        }
        FlushFileBuffers(h);
        CloseHandle(h);
    }

    std::vector<u64> offsets(num_ops);
    for (u64 i = 0; i < num_ops; ++i) {
        offsets[i] = i * static_cast<u64>(config.block_size);
    }
    if (!config.sequential) {
        std::mt19937_64 rng(0x57494E494E464552ULL);
        std::shuffle(offsets.begin(), offsets.end(), rng);
    }

    std::vector<f64> latencies_us;
    latencies_us.reserve(static_cast<size_t>(num_ops));

    const auto start_tp = std::chrono::steady_clock::now();

    if (config.use_iocp) {
        AsyncIoEngine engine;
        AsyncIoConfig aio_cfg;
        aio_cfg.max_queue_depth = std::max<u32>(config.queue_depth, 1);
        aio_cfg.worker_threads = 1;
        Status st = engine.initialize(aio_cfg);
        if (!st) {
            std::filesystem::remove(bench_file, ec);
            return st;
        }

        auto fh_res = engine.open_file(bench_file, config.write_mode, false, config.unbuffered);
        if (!fh_res) {
            std::filesystem::remove(bench_file, ec);
            return fh_res.status();
        }
        const FileHandleId fh = fh_res.value();

        const u32 slots = config.queue_depth;
        std::vector<void*> buffers(slots, nullptr);
        for (u32 s = 0; s < slots; ++s) {
            buffers[s] = _aligned_malloc(config.block_size, 4096);
            if (buffers[s] == nullptr) {
                for (u32 j = 0; j < s; ++j) {
                    _aligned_free(buffers[j]);
                }
                engine.close_file(fh);
                engine.shutdown();
                std::filesystem::remove(bench_file, ec);
                return Status::error(StatusCode::OutOfMemory, "Failed to allocate aligned IO buffer");
            }
            std::memset(buffers[s], 0x5A, config.block_size);
        }

        std::vector<u64> pending_reqs(slots, 0);
        std::vector<bool> slot_active(slots, false);

        u64 op_idx = 0;
        u32 slot_cursor = 0;
        while (op_idx < num_ops) {
            const u32 s = slot_cursor % slots;
            if (slot_active[s]) {
                auto comp = engine.wait(pending_reqs[s]);
                if (!comp || !comp.value().status) {
                    for (void* ptr : buffers) {
                        _aligned_free(ptr);
                    }
                    engine.close_file(fh);
                    engine.shutdown();
                    std::filesystem::remove(bench_file, ec);
                    return comp ? comp.value().status : comp.status();
                }
                latencies_us.push_back(static_cast<f64>(comp.value().latency_us));
                slot_active[s] = false;
            }

            Result<u64> sub = config.write_mode
                                  ? engine.submit_write(fh, offsets[op_idx], buffers[s], config.block_size)
                                  : engine.submit_read(fh, offsets[op_idx], buffers[s], config.block_size);
            if (!sub) {
                for (void* ptr : buffers) {
                    _aligned_free(ptr);
                }
                engine.close_file(fh);
                engine.shutdown();
                std::filesystem::remove(bench_file, ec);
                return sub.status();
            }
            pending_reqs[s] = sub.value();
            slot_active[s] = true;
            ++op_idx;
            ++slot_cursor;
        }

        for (u32 s = 0; s < slots; ++s) {
            if (slot_active[s]) {
                auto comp = engine.wait(pending_reqs[s]);
                if (!comp || !comp.value().status) {
                    for (void* ptr : buffers) {
                        _aligned_free(ptr);
                    }
                    engine.close_file(fh);
                    engine.shutdown();
                    std::filesystem::remove(bench_file, ec);
                    return comp ? comp.value().status : comp.status();
                }
                latencies_us.push_back(static_cast<f64>(comp.value().latency_us));
            }
        }

        if (config.write_mode) {
            engine.flush_file(fh);
        }
        engine.close_file(fh);
        engine.shutdown();
        for (void* ptr : buffers) {
            _aligned_free(ptr);
        }
    } else {
        const DWORD access = config.write_mode ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
        const DWORD flags = config.unbuffered
                                ? (FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH)
                                : FILE_ATTRIBUTE_NORMAL;
        HANDLE h = CreateFileW(bench_file.c_str(), access, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, flags, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            std::filesystem::remove(bench_file, ec);
            return Status::error(StatusCode::IoError,
                                 "Open bench file failed: " + format_win32_error(GetLastError()));
        }

        void* buf = _aligned_malloc(config.block_size, 4096);
        if (buf == nullptr) {
            CloseHandle(h);
            std::filesystem::remove(bench_file, ec);
            return Status::error(StatusCode::OutOfMemory, "Failed to allocate aligned buffer");
        }
        std::memset(buf, 0x3C, config.block_size);

        for (u64 i = 0; i < num_ops; ++i) {
            LARGE_INTEGER li{};
            li.QuadPart = static_cast<LONGLONG>(offsets[i]);
            const u64 t0 = now_us();
            if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) {
                DWORD err = GetLastError();
                _aligned_free(buf);
                CloseHandle(h);
                std::filesystem::remove(bench_file, ec);
                return Status::error(StatusCode::IoError, format_win32_error(err));
            }
            DWORD xfer = 0;
            BOOL ok = config.write_mode
                          ? WriteFile(h, buf, config.block_size, &xfer, nullptr)
                          : ReadFile(h, buf, config.block_size, &xfer, nullptr);
            if (!ok || xfer != config.block_size) {
                DWORD err = GetLastError();
                _aligned_free(buf);
                CloseHandle(h);
                std::filesystem::remove(bench_file, ec);
                return Status::error(StatusCode::IoError, format_win32_error(err));
            }
            const u64 t1 = now_us();
            latencies_us.push_back(static_cast<f64>(t1 >= t0 ? t1 - t0 : 0));
        }

        if (config.write_mode) {
            FlushFileBuffers(h);
        }
        _aligned_free(buf);
        CloseHandle(h);
    }

    const auto end_tp = std::chrono::steady_clock::now();
    std::filesystem::remove(bench_file, ec);

    const f64 elapsed_ms = std::chrono::duration<f64, std::milli>(end_tp - start_tp).count();
    const f64 elapsed_s = std::max(elapsed_ms / 1000.0, 1e-9);
    const f64 total_mb = static_cast<f64>(file_bytes) / (1024.0 * 1024.0);

    f64 sum_lat = 0.0;
    for (f64 v : latencies_us) {
        sum_lat += v;
    }
    std::sort(latencies_us.begin(), latencies_us.end());
    const size_t p99_idx = latencies_us.empty()
                               ? 0
                               : std::min<size_t>(latencies_us.size() - 1,
                                                  static_cast<size_t>(0.99 * static_cast<f64>(latencies_us.size())));

    IoBenchResult result;
    result.config = config;
    result.bytes_processed = file_bytes;
    result.operations = num_ops;
    result.elapsed_ms = elapsed_ms;
    result.throughput_mb_s = total_mb / elapsed_s;
    result.avg_latency_us = latencies_us.empty() ? 0.0 : sum_lat / static_cast<f64>(latencies_us.size());
    result.p99_latency_us = latencies_us.empty() ? 0.0 : latencies_us[p99_idx];
    return result;
}

}  // namespace wininfer::storage
