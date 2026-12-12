// WinInfer Hardware Detection Implementation
// Owner: Agent A (Architecture and Integration)

#include "wininfer/diagnostics/hardware_info.hpp"

#include <windows.h>
#include <intrin.h>
#include <array>
#include <cstring>
#include <sstream>
#include <vector>

namespace wininfer::diag {

HardwareInfo query_hardware_info() {
    HardwareInfo info{};

    // CPU brand string via CPUID 0x80000002..0x80000004
    std::array<int, 4> cpu_info{};
    __cpuid(cpu_info.data(), static_cast<int>(0x80000000));
    const unsigned int max_ext = static_cast<unsigned int>(cpu_info[0]);
    if (max_ext >= 0x80000004) {
        char brand[49]{};
        for (int i = 0; i < 3; ++i) {
            __cpuid(cpu_info.data(), static_cast<int>(0x80000002 + i));
            std::memcpy(brand + i * 16, cpu_info.data(), 16);
        }
        info.cpu_brand = brand;
        while (!info.cpu_brand.empty() && info.cpu_brand.back() == ' ') {
            info.cpu_brand.pop_back();
        }
    }

    // Feature flags: FMA (ECX bit 12 in leaf 1), F16C (ECX bit 29 in leaf 1), AVX2 (EBX bit 5 in leaf 7)
    __cpuid(cpu_info.data(), 1);
    const bool os_avx = ((cpu_info[2] & (1 << 27)) != 0) && ((cpu_info[2] & (1 << 28)) != 0);
    info.has_fma = (cpu_info[2] & (1 << 12)) != 0;
    info.has_f16c = (cpu_info[2] & (1 << 29)) != 0;

    __cpuidex(cpu_info.data(), 7, 0);
    info.has_avx2 = os_avx && ((cpu_info[1] & (1 << 5)) != 0);

    // Logical processors & physical cores via GetLogicalProcessorInformationEx
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<u8> buf(len);
        if (GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            DWORD offset = 0;
            while (offset < len) {
                auto* ptr = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
                if (ptr->Relationship == RelationProcessorCore) {
                    info.physical_cores += 1;
                    for (WORD g = 0; g < ptr->Processor.GroupCount; ++g) {
                        KAFFINITY mask = ptr->Processor.GroupMask[g].Mask;
                        while (mask != 0) {
                            info.logical_threads += static_cast<u32>(mask & 1);
                            mask >>= 1;
                        }
                    }
                }
                offset += ptr->Size;
            }
        }
    }

    // Memory status
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        info.total_ram_bytes = static_cast<u64>(mem.ullTotalPhys);
        info.avail_ram_bytes = static_cast<u64>(mem.ullAvailPhys);
    }

    return info;
}

std::string format_hardware_info(const HardwareInfo& info) {
    std::ostringstream oss;
    oss << "CPU: " << info.cpu_brand << "\n"
        << "Cores/Threads: " << info.physical_cores << " physical / " << info.logical_threads << " logical\n"
        << "SIMD: AVX2=" << (info.has_avx2 ? "yes" : "no")
        << " FMA=" << (info.has_fma ? "yes" : "no")
        << " F16C=" << (info.has_f16c ? "yes" : "no") << "\n"
        << "RAM: " << (info.avail_ram_bytes / (1024ULL * 1024ULL)) << " MiB free / "
        << (info.total_ram_bytes / (1024ULL * 1024ULL)) << " MiB total\n";
    return oss.str();
}

}  // namespace wininfer::diag
