#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
using f64 = double;

static f64 now_us() {
    static LARGE_INTEGER freq = []() {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER c{};
    QueryPerformanceCounter(&c);
    return static_cast<f64>(c.QuadPart) * 1e6 / static_cast<f64>(freq.QuadPart);
}

static bool create_test_file(const wchar_t* path, u64 size_bytes) {
    HANDLE h = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const u64 chunk = 4ULL * 1024ULL * 1024ULL;
    void* buf = _aligned_malloc(chunk, 4096);
    if (!buf) { CloseHandle(h); return false; }
    std::memset(buf, 0xA5, chunk);
    for (u64 off = 0; off < size_bytes; off += chunk) {
        u32 to_write = static_cast<u32>(std::min(chunk, size_bytes - off));
        DWORD written = 0;
        if (!WriteFile(h, buf, to_write, &written, nullptr) || written != to_write) {
            _aligned_free(buf);
            CloseHandle(h);
            return false;
        }
    }
    FlushFileBuffers(h);
    _aligned_free(buf);
    CloseHandle(h);
    return true;
}

struct LatStats {
    f64 avg_us = 0, p50_us = 0, p95_us = 0, p99_us = 0;
};

static LatStats compute_lat(std::vector<f64>& lats) {
    LatStats s{};
    if (lats.empty()) return s;
    std::sort(lats.begin(), lats.end());
    f64 sum = 0.0;
    for (f64 v : lats) sum += v;
    s.avg_us = sum / static_cast<f64>(lats.size());
    s.p50_us = lats[lats.size() / 2];
    s.p95_us = lats[std::min(lats.size() - 1, (lats.size() * 95) / 100)];
    s.p99_us = lats[std::min(lats.size() - 1, (lats.size() * 99) / 100)];
    return s;
}

static void bench_iocp(const wchar_t* path, u64 file_size, const char* label,
                       bool seq, bool unbuffered, u64 block_size, u32 qd, u32 num_readers,
                       u64 total_ops_per_reader, f64 duration_sec = 0.0) {
    struct Slot {
        OVERLAPPED ov{};
        void* buf = nullptr;
        f64 submit_us = 0;
        u64 offset = 0;
    };

    std::atomic<u64> total_bytes{0};
    std::vector<std::vector<f64>> thread_lats(num_readers);
    f64 t_start = now_us();

    auto worker = [&](u32 tid) {
        DWORD flags = FILE_FLAG_OVERLAPPED;
        if (unbuffered) flags |= FILE_FLAG_NO_BUFFERING;
        if (seq) flags |= FILE_FLAG_SEQUENTIAL_SCAN;
        else flags |= FILE_FLAG_RANDOM_ACCESS;

        HANDLE fh = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        HANDLE iocp = CreateIoCompletionPort(fh, nullptr, 0, 1);
        if (fh == INVALID_HANDLE_VALUE || !iocp) {
            if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
            return;
        }

        std::vector<Slot> slots(qd);
        for (u32 i = 0; i < qd; ++i) {
            slots[i].buf = _aligned_malloc(block_size, 4096);
        }

        std::mt19937_64 rng(49000 + tid);
        u64 max_blocks = file_size / block_size;
        u64 seq_idx = (tid * (max_blocks / std::max(1u, num_readers))) % max_blocks;
        u64 submitted = 0, completed = 0;

        auto submit_slot = [&](Slot& s) {
            std::memset(&s.ov, 0, sizeof(OVERLAPPED));
            u64 blk = seq ? (seq_idx++ % max_blocks) : (rng() % max_blocks);
            s.offset = blk * block_size;
            s.ov.Offset = static_cast<DWORD>(s.offset & 0xFFFFFFFFULL);
            s.ov.OffsetHigh = static_cast<DWORD>(s.offset >> 32);
            s.submit_us = now_us();
            DWORD rd = 0;
            BOOL ok = ReadFile(fh, s.buf, static_cast<DWORD>(block_size), &rd, &s.ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                return false;
            }
            submitted++;
            return true;
        };

        auto should_stop = [&]() {
            if (duration_sec > 0.0) {
                return (now_us() - t_start) >= duration_sec * 1e6;
            }
            return submitted >= total_ops_per_reader;
        };

        for (u32 i = 0; i < qd && !should_stop(); ++i) {
            submit_slot(slots[i]);
        }

        while (completed < submitted) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED pov = nullptr;
            if (!GetQueuedCompletionStatus(iocp, &bytes, &key, &pov, INFINITE) && !pov) break;
            Slot* s = reinterpret_cast<Slot*>(pov);
            f64 done_us = now_us();
            thread_lats[tid].push_back(done_us - s->submit_us);
            total_bytes.fetch_add(bytes, std::memory_order_relaxed);
            completed++;
            if (!should_stop()) {
                submit_slot(*s);
            }
        }

        for (u32 i = 0; i < qd; ++i) _aligned_free(slots[i].buf);
        CloseHandle(iocp);
        CloseHandle(fh);
    };

    std::vector<std::thread> threads;
    for (u32 t = 0; t < num_readers; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();
    f64 elapsed_s = (now_us() - t_start) / 1e6;

    std::vector<f64> all_lats;
    for (auto& tl : thread_lats) all_lats.insert(all_lats.end(), tl.begin(), tl.end());
    LatStats ls = compute_lat(all_lats);
    f64 mb_s = (static_cast<f64>(total_bytes.load()) / (1024.0 * 1024.0)) / elapsed_s;
    f64 iops = static_cast<f64>(all_lats.size()) / elapsed_s;

    std::printf("%-26s | %s | %s | blk=%7llu | QD=%2u | rd=%u | dur=%.2fs | MB/s=%8.2f | IOPS=%9.1f | p50=%7.1fus | p95=%7.1fus | p99=%7.1fus\n",
                label, seq ? "Seq " : "Rand", unbuffered ? "Unbuf" : "Buff ",
                static_cast<unsigned long long>(block_size), qd, num_readers, elapsed_s,
                mb_s, iops, ls.p50_us, ls.p95_us, ls.p99_us);
}

int main() {
    const wchar_t* path = L"D:\\WinInfer\\artifacts\\campaign_049\\ssd_test.bin";
    const u64 file_size = 1024ULL * 1024ULL * 1024ULL; // 1 GiB
    std::printf("Creating 1 GiB test file at D:\\WinInfer\\artifacts\\campaign_049\\ssd_test.bin...\n");
    if (!create_test_file(path, file_size)) {
        std::printf("Failed to create test file!\n");
        return 1;
    }

    std::printf("\n--- 049.03 & 049.07 Sequential Read (Unbuffered vs Buffered, 1 GiB file) ---\n");
    bench_iocp(path, file_size, "seq_1M_unbuf_qd1", true, true, 1024 * 1024, 1, 1, 512);
    bench_iocp(path, file_size, "seq_1M_unbuf_qd8", true, true, 1024 * 1024, 8, 1, 1024);
    bench_iocp(path, file_size, "seq_4M_unbuf_qd8", true, true, 4 * 1024 * 1024, 8, 1, 256);
    bench_iocp(path, file_size, "seq_1M_buff_warm_qd8", true, false, 1024 * 1024, 8, 1, 1024);
    bench_iocp(path, file_size, "seq_4M_buff_warm_qd8", true, false, 4 * 1024 * 1024, 8, 1, 256);

    std::printf("\n--- 049.04 Random Read (Unbuffered, QD=8, 1 GiB file) ---\n");
    bench_iocp(path, file_size, "rand_4K_unbuf_qd8", false, true, 4096, 8, 1, 8192);
    bench_iocp(path, file_size, "rand_16K_unbuf_qd8", false, true, 16384, 8, 1, 4096);
    bench_iocp(path, file_size, "rand_64K_unbuf_qd8", false, true, 65536, 8, 1, 2048);
    bench_iocp(path, file_size, "rand_256K_unbuf_qd8", false, true, 262144, 8, 1, 1024);
    bench_iocp(path, file_size, "rand_1M_unbuf_qd8", false, true, 1048576, 8, 1, 512);

    std::printf("\n--- 049.05 Queue-Depth & Concurrency Sweep (Unbuffered, 576 KiB Expert Tensor Size) ---\n");
    const u64 exp_size = 576ULL * 1024ULL; // 589,824 bytes = 144 * 4096 (exact Q4_K expert tensor!)
    bench_iocp(path, file_size, "rand_576K_qd1_r1", false, true, exp_size, 1, 1, 512);
    bench_iocp(path, file_size, "rand_576K_qd2_r1", false, true, exp_size, 2, 1, 512);
    bench_iocp(path, file_size, "rand_576K_qd4_r1", false, true, exp_size, 4, 1, 512);
    bench_iocp(path, file_size, "rand_576K_qd8_r1", false, true, exp_size, 8, 1, 512);
    bench_iocp(path, file_size, "rand_576K_qd16_r1", false, true, exp_size, 16, 1, 512);
    bench_iocp(path, file_size, "rand_576K_qd4_r2", false, true, exp_size, 4, 2, 256);
    bench_iocp(path, file_size, "rand_576K_qd4_r4", false, true, exp_size, 4, 4, 256);
    bench_iocp(path, file_size, "rand_576K_qd4_r6", false, true, exp_size, 4, 6, 256);

    std::printf("\n--- 049.06 Sustained 10s Unbuffered Sequential Read (1 MiB, QD=8, 2 readers) ---\n");
    bench_iocp(path, file_size, "sustained_10s_1M_qd8_r2", true, true, 1024 * 1024, 8, 2, 0, 10.0);

    DeleteFileW(path);
    std::printf("\nCleaned up ssd_test.bin.\n");
    return 0;
}
