// Owner: Agent E (HyperCache and Storage)
// NVMe SSD Storage Benchmark (Sequential & Random, 4KB/64KB/256KB/1MB, Queue Depths 1/4/8/16)

#include "wininfer/storage/async_io.hpp"

#include <array>
#include <iomanip>
#include <iostream>

using namespace wininfer;
using namespace wininfer::storage;

int main() {
    constexpr std::array<u32, 4> kBlockSizes = {
        4U * 1024U,
        64U * 1024U,
        256U * 1024U,
        1024U * 1024U
    };
    constexpr std::array<u32, 4> kQueueDepths = {1U, 4U, 8U, 16U};

    std::cout << "WinInfer NVMe SSD Benchmark (Dir: D:\\WinInfer\\cache\\hypercache)\n";
    std::cout << std::left
              << std::setw(6) << "Mode"
              << std::setw(9) << "Pattern"
              << std::setw(10) << "BlockSz"
              << std::setw(6) << "QD"
              << std::setw(14) << "MB/s"
              << std::setw(14) << "AvgLat(us)"
              << std::setw(14) << "P99Lat(us)"
              << "\n";
    std::cout << std::string(73, '-') << "\n";

    for (bool write_mode : {false, true}) {
        for (bool sequential : {true, false}) {
            for (u32 bs : kBlockSizes) {
                for (u32 qd : kQueueDepths) {
                    IoBenchConfig cfg;
                    cfg.directory = R"(D:\WinInfer\cache\hypercache)";
                    cfg.block_size = bs;
                    cfg.queue_depth = qd;
                    // Keep 4KB random quick (4MB) and larger blocks 16MB
                    cfg.total_bytes = (bs <= 4096U && !sequential)
                                          ? (4ULL * 1024ULL * 1024ULL)
                                          : (16ULL * 1024ULL * 1024ULL);
                    cfg.sequential = sequential;
                    cfg.write_mode = write_mode;
                    cfg.use_iocp = true;
                    cfg.unbuffered = true;

                    auto res = run_ssd_benchmark(cfg);
                    if (!res) {
                        std::cerr << "Benchmark failed: " << res.status().message() << "\n";
                        return 1;
                    }

                    const auto& r = res.value();
                    std::cout << std::left
                              << std::setw(6) << (write_mode ? "Write" : "Read")
                              << std::setw(9) << (sequential ? "Seq" : "Rand")
                              << std::setw(10) << (std::to_string(bs / 1024U) + "KB")
                              << std::setw(6) << qd
                              << std::fixed << std::setprecision(2)
                              << std::setw(14) << r.throughput_mb_s
                              << std::setw(14) << r.avg_latency_us
                              << std::setw(14) << r.p99_latency_us
                              << "\n";
                }
            }
        }
    }

    return 0;
}
