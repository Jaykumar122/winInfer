#pragma once
// WinInfer Diagnostics Logger
// Owner: Agent A (Architecture and Integration)

#include <mutex>
#include <string>
#include <string_view>

namespace wininfer::diag {

enum class LogLevel {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3
};

class Logger {
public:
    static Logger& instance();
    void set_level(LogLevel level) noexcept;
    void set_log_file(const std::string& path);
    void log(LogLevel level, std::string_view component, std::string_view msg);

private:
    Logger() = default;
    std::mutex mu_;
    LogLevel level_ = LogLevel::Info;
    std::string log_path_;
};

}  // namespace wininfer::diag
