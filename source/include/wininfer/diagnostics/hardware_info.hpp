#pragma once
// WinInfer Hardware Detection & Telemetry
// Owner: Agent A (Architecture and Integration)

#include "wininfer/core/types.hpp"
#include <string>

namespace wininfer::diag {

struct HardwareInfo {
    std::string cpu_brand;
    u32 physical_cores = 0;
    u32 logical_threads = 0;
    bool has_avx2 = false;
    bool has_fma = false;
    bool has_f16c = false;
    u64 total_ram_bytes = 0;
    u64 avail_ram_bytes = 0;
};

HardwareInfo query_hardware_info();
std::string format_hardware_info(const HardwareInfo& info);

}  // namespace wininfer::diag
