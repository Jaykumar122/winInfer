// WinInfer Diagnostics Logger Implementation
// Owner: Agent A (Architecture and Integration)

#include "wininfer/diagnostics/logger.hpp"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace wininfer::diag {

Logger& Logger::instance() {
    static Logger inst;
    return inst;
}

void Logger::set_level(LogLevel level) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    level_ = level;
}

void Logger::set_log_file(const std::string& path) {
    std::lock_guard<std::mutex> lock(mu_);
    log_path_ = path;
}

void Logger::log(LogLevel level, std::string_view component, std::string_view msg) {
    std::lock_guard<std::mutex> lock(mu_);
    if (static_cast<int>(level) < static_cast<int>(level_)) {
        return;
    }
    const char* lvl_str = "INFO";
    switch (level) {
        case LogLevel::Debug: lvl_str = "DEBUG"; break;
        case LogLevel::Info:  lvl_str = "INFO"; break;
        case LogLevel::Warn:  lvl_str = "WARN"; break;
        case LogLevel::Error: lvl_str = "ERROR"; break;
    }
    auto now = std::chrono::system_clock::now();
    auto tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_val{};
    localtime_s(&tm_val, &tt);

    std::ostringstream oss;
    oss << std::put_time(&tm_val, "%Y-%m-%d %H:%M:%S")
        << " [" << lvl_str << "] [" << component << "] " << msg << "\n";
    const std::string line = oss.str();

    std::cerr << line;
    if (!log_path_.empty()) {
        std::ofstream ofs(log_path_, std::ios::app);
        if (ofs) {
            ofs << line;
        }
    }
}

}  // namespace wininfer::diag
