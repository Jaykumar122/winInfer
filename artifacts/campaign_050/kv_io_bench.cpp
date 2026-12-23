#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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

static void run_op(const wchar_t* path, u64 file_size, const char* label,
                   bool is_write, bool seq, u64 block_size, u32 qd, u64 total_ops) {
    struct Slot {
        OVERLAPPED ov{};
        void* buf = nullptr;
        f64 submit_us = 0;
    };
    DWORD access = is_write ? (GENERIC_READ | GENERIC_WRITE) : GENERIC_READ;
    DWORD flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | (seq ? FILE_FLAG_SEQUENTIAL_SCAN : FILE_FLAG_RANDOM_ACCESS);
    HANDLE fh = CreateFileW(path, access, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, flags, nullptr);
    HANDLE iocp = CreateIoCompletionPort(fh, nullptr, 0, 1);
    if (fh == INVALID_HANDLE_VALUE || !iocp) {
        if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
        return;
    }

    std::vector<Slot> slots(qd);
    for (u32 i = 0; i < qd; ++i) {
        slots[i].buf = _aligned_malloc(block_size, 4096);
        std::memset(slots[i].buf, 0x5A, block_size);
    }

    std::mt19937_64 rng(50050);
    u64 max_blocks = file_size / block_size;
    u64 seq_idx = 0, submitted = 0, completed = 0, total_bytes = 0;
    std::vector<f64> lats;
    lats.reserve(total_ops);

    f64 t0 = now_us();
    auto submit_slot = [&](Slot& s) {
        std::memset(&s.ov, 0, sizeof(OVERLAPPED));
        u64 blk = seq ? (seq_idx++ % max_blocks) : (rng() % max_blocks);
        u64 off = blk * block_size;
        s.ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        s.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        s.submit_us = now_us();
        DWORD io_bytes = 0;
        BOOL ok = is_write ? WriteFile(fh, s.buf, static_cast<DWORD>(block_size), &io_bytes, &s.ov)
                           : ReadFile(fh, s.buf, static_cast<DWORD>(block_size), &io_bytes, &s.ov);
        if (!ok && GetLastError() != ERROR_IO_PENDING) return false;
        submitted++;
        return true;
    };

    for (u32 i = 0; i < qd && submitted < total_ops; ++i) submit_slot(slots[i]);
    while (completed < submitted) {
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        LPOVERLAPPED pov = nullptr;
        if (!GetQueuedCompletionStatus(iocp, &bytes, &key, &pov, INFINITE) && !pov) break;
        Slot* s = reinterpret_cast<Slot*>(pov);
        lats.push_back(now_us() - s->submit_us);
        total_bytes += bytes;
        completed++;
        if (submitted < total_ops) submit_slot(*s);
    }
    f64 elapsed_s = (now_us() - t0) / 1e6;
    std::sort(lats.begin(), lats.end());
    f64 avg = 0;
    for (f64 v : lats) avg += v;
    avg /= std::max<size_t>(1, lats.size());
    f64 p50 = lats[lats.size() / 2];
    f64 p95 = lats[std::min(lats.size() - 1, (lats.size() * 95) / 100)];
    f64 p99 = lats[std::min(lats.size() - 1, (lats.size() * 99) / 100)];
    f64 mb_s = (static_cast<f64>(total_bytes) / (1024.0 * 1024.0)) / elapsed_s;
    f64 iops = static_cast<f64>(lats.size()) / elapsed_s;

    std::printf("%-22s | %-5s | %-4s | blk=%6llu | QD=%2u | MB/s=%8.2f | IOPS=%8.1f | avg=%7.1f | p50=%7.1f | p95=%7.1f | p99=%7.1f\n",
                label, is_write ? "Write" : "Read", seq ? "Seq" : "Rand",
                static_cast<unsigned long long>(block_size), qd, mb_s, iops, avg, p50, p95, p99);

    for (u32 i = 0; i < qd; ++i) _aligned_free(slots[i].buf);
    CloseHandle(iocp);
    CloseHandle(fh);
}

int main() {
    const wchar_t* path = L"D:\\WinInfer\\artifacts\\campaign_050\\kv_io_test.bin";
    const u64 file_size = 512ULL * 1024ULL * 1024ULL;
    HANDLE h = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return 1;
    void* buf = _aligned_malloc(4ULL * 1024ULL * 1024ULL, 4096);
    std::memset(buf, 0x33, 4ULL * 1024ULL * 1024ULL);
    for (u64 off = 0; off < file_size; off += 4ULL * 1024ULL * 1024ULL) {
        DWORD w = 0;
        WriteFile(h, buf, 4U * 1024U * 1024U, &w, nullptr);
    }
    FlushFileBuffers(h);
    _aligned_free(buf);
    CloseHandle(h);

    for (u64 blk : {16384ULL, 65536ULL, 262144ULL, 589824ULL}) {
        u64 ops = (blk <= 65536ULL) ? 1024 : 256;
        run_op(path, file_size, "rand_read_qd4", false, false, blk, 4, ops);
        run_op(path, file_size, "rand_write_qd4", true, false, blk, 4, ops);
        run_op(path, file_size, "seq_write_qd4", true, true, blk, 4, ops);
    }
    DeleteFileW(path);
    return 0;
}
