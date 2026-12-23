#pragma once
// Owner: Agent C (CPU TurboCore)

#include "wininfer/core/types.hpp"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace wininfer::cpu {

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)  // structure was padded due to alignment specifier (intentional alignas(64))
#endif

class ThreadPool {
public:
    static constexpr u32 kMinThreads = 1;
    static constexpr u32 kMaxThreads = 12;

    explicit ThreadPool(u32 num_threads = 1, bool pin_physical_cores = false, u32 idle_spin_count = 131072u);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    ThreadPool(ThreadPool&&) = delete;
    ThreadPool& operator=(ThreadPool&&) = delete;

    u32 num_threads() const noexcept { return num_threads_; }
    bool pin_physical_cores() const noexcept { return pin_physical_cores_; }

    // Executes fn(i) for every i in [begin, end).
    // Calling thread participates as worker 0; when num_threads() == 1,
    // executes inline with zero synchronization overhead.
    template <typename Fn>
    void parallel_for(u64 begin, u64 end, Fn&& fn) {
        if (begin >= end) {
            return;
        }
        const u64 total = end - begin;
        if (num_threads_ <= 1 || total <= 1) {
            for (u64 i = begin; i < end; ++i) {
                fn(i);
            }
            return;
        }

        using FnType = std::remove_reference_t<Fn>;
        auto trampoline = +[](void* ctx, u64 chunk_begin, u64 chunk_end) {
            FnType& f = *static_cast<FnType*>(ctx);
            for (u64 i = chunk_begin; i < chunk_end; ++i) {
                f(i);
            }
        };
        dispatch_parallel(begin, end, trampoline, static_cast<void*>(&fn));
    }

    // Executes fn(chunk_begin, chunk_end) over contiguous disjoint sub-ranges of [begin, end).
    template <typename RangeFn>
    void parallel_for_range(u64 begin, u64 end, RangeFn&& fn) {
        if (begin >= end) {
            return;
        }
        const u64 total = end - begin;
        if (num_threads_ <= 1 || total <= 1) {
            fn(begin, end);
            return;
        }

        using FnType = std::remove_reference_t<RangeFn>;
        auto trampoline = +[](void* ctx, u64 chunk_begin, u64 chunk_end) {
            FnType& f = *static_cast<FnType*>(ctx);
            f(chunk_begin, chunk_end);
        };
        dispatch_parallel(begin, end, trampoline, static_cast<void*>(&fn));
    }

private:
    using ChunkFn = void (*)(void* ctx, u64 chunk_begin, u64 chunk_end);

    void dispatch_parallel(u64 begin, u64 end, ChunkFn fn, void* ctx);
    void worker_loop(u32 worker_index);

    u32 num_threads_ = 1;
    bool pin_physical_cores_ = false;
    u32 idle_spin_count_ = 131072u;
    u64 prev_caller_affinity_ = 0;

    std::vector<std::thread> workers_;
    std::vector<u64> core_masks_;

    std::mutex dispatch_mutex_;
    std::mutex queue_mutex_;
    std::condition_variable cv_work_;

    ChunkFn current_fn_ = nullptr;
    void* current_ctx_ = nullptr;
    u64 task_begin_ = 0;
    u64 task_end_ = 0;
    u32 active_workers_ = 0;

    alignas(64) std::atomic<u64> generation_{0};
    alignas(64) std::atomic<u32> remaining_workers_{0};
    alignas(64) std::atomic<u32> sleeping_workers_{0};
    alignas(64) std::atomic<bool> stop_{false};
};

#ifdef _MSC_VER
#pragma warning(pop)
#endif

}  // namespace wininfer::cpu
