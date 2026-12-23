// Owner: Agent C (CPU TurboCore)

#include "wininfer/cpu/thread_pool.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <immintrin.h>

#include <algorithm>
#include <cstring>

namespace wininfer::cpu {

namespace {

// Returns core masks ordered so that all distinct physical cores come first
// (one logical processor per physical core), followed by their SMT siblings.
// This ensures threads 0..(P-1) avoid SMT contention, and threads >= P wrap
// cleanly onto sibling logical processors instead of clashing on core 0.
std::vector<u64> query_physical_core_masks() {
    std::vector<u64> primary_masks;
    std::vector<u64> sibling_masks;

    DWORD buffer_bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_bytes);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || buffer_bytes == 0) {
        return primary_masks;
    }

    std::vector<u8> buffer(buffer_bytes);
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &buffer_bytes)) {
        return primary_masks;
    }

    u64 offset = 0;
    while (offset < buffer_bytes) {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buffer.data() + offset);
        if (entry->Relationship == RelationProcessorCore && entry->Processor.GroupCount > 0) {
            const KAFFINITY mask = entry->Processor.GroupMask[0].Mask;
            if (mask != 0) {
                const u64 full_mask = static_cast<u64>(mask);
                const u64 first_lp = full_mask & (~full_mask + 1ULL);
                primary_masks.push_back(first_lp);

                u64 rem = full_mask & ~first_lp;
                while (rem != 0) {
                    const u64 next_lp = rem & (~rem + 1ULL);
                    sibling_masks.push_back(next_lp);
                    rem &= ~next_lp;
                }
            }
        }
        offset += entry->Size;
    }

    primary_masks.insert(primary_masks.end(), sibling_masks.begin(), sibling_masks.end());
    return primary_masks;
}

}  // namespace

ThreadPool::ThreadPool(u32 num_threads, bool pin_physical_cores, u32 idle_spin_count)
    : num_threads_(std::clamp(num_threads, kMinThreads, kMaxThreads)),
      pin_physical_cores_(pin_physical_cores),
      idle_spin_count_(idle_spin_count) {
    if (pin_physical_cores_) {
        core_masks_ = query_physical_core_masks();
        if (!core_masks_.empty()) {
            const DWORD_PTR prev = SetThreadAffinityMask(
                GetCurrentThread(), static_cast<DWORD_PTR>(core_masks_[0]));
            prev_caller_affinity_ = static_cast<u64>(prev);
        }
    }

    if (num_threads_ <= 1) {
        return;
    }

    workers_.reserve(num_threads_ - 1);
    for (u32 i = 1; i < num_threads_; ++i) {
        workers_.emplace_back(&ThreadPool::worker_loop, this, i);
    }
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    if (prev_caller_affinity_ != 0) {
        SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(prev_caller_affinity_));
    }
}

void ThreadPool::dispatch_parallel(u64 begin, u64 end, ChunkFn fn, void* ctx) {
    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);

    const u64 total = end - begin;
    const u32 active = static_cast<u32>(std::min<u64>(num_threads_, total));
    // Campaign 033: Require all background workers to participate in every generation
    // barrier (workers >= active skip current_fn_ but still advance my_gen and
    // decrement remaining_workers_) so a preempted worker can never read fields from
    // generation G+1 while holding my_gen == G and invoke a dangling stack lambda ctx.
    const u32 bg_workers = num_threads_ - 1;

    // Lock-free publish when all workers are awake and spinning.
    current_fn_ = fn;
    current_ctx_ = ctx;
    task_begin_ = begin;
    task_end_ = end;
    active_workers_ = active;
    remaining_workers_.store(bg_workers, std::memory_order_release);
    generation_.fetch_add(1, std::memory_order_seq_cst);

    if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
        }
        cv_work_.notify_all();
    }

    // Calling thread executes chunk 0.
    const u64 chunk0_end = begin + total / active;
    fn(ctx, begin, chunk0_end);

    // Wait for background workers to finish.
    u32 spins = 0;
    while (remaining_workers_.load(std::memory_order_acquire) != 0) {
        if (spins < 4096) {
            _mm_pause();
            ++spins;
        } else {
            std::this_thread::yield();
        }
    }
}

void ThreadPool::worker_loop(u32 worker_index) {
    if (pin_physical_cores_ && !core_masks_.empty()) {
        const u64 mask = core_masks_[worker_index % core_masks_.size()];
        SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(mask));
    }

    u64 my_gen = 0;
    for (;;) {
        // Spin idle_spin_count_ pauses before sleeping: decode pool uses ~131K (~1 ms on Zen 2)
        // to bridge GPU DeltaNet/HC waits; SMT prefill pool uses a shorter spin (~8K) so idle
        // sibling threads yield power/execution units during GPU prefill waits.
        bool has_work = false;
        for (u32 spin = 0; spin < idle_spin_count_; ++spin) {
            if (generation_.load(std::memory_order_acquire) != my_gen) {
                has_work = true;
                break;
            }
            if (stop_.load(std::memory_order_acquire)) {
                return;
            }
            _mm_pause();
        }

        if (!has_work) {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
            cv_work_.wait(lock, [&]() {
                return stop_.load(std::memory_order_acquire) ||
                       generation_.load(std::memory_order_acquire) != my_gen;
            });
            sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
            if (stop_.load(std::memory_order_acquire) &&
                generation_.load(std::memory_order_acquire) == my_gen) {
                break;
            }
        }

        my_gen = generation_.load(std::memory_order_acquire);
        const u32 active = active_workers_;
        if (worker_index < active) {
            const u64 b = task_begin_;
            const u64 e = task_end_;
            const u64 total = e - b;
            const u64 chunk_begin = b + (total * worker_index) / active;
            const u64 chunk_end = b + (total * (worker_index + 1)) / active;
            current_fn_(current_ctx_, chunk_begin, chunk_end);
        }
        remaining_workers_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

}  // namespace wininfer::cpu
