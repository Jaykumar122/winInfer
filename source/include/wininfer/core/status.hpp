#pragma once
// WinInfer Status & Error Handling
// Owner: Agent A (Architecture and Integration)

#include <string>
#include <utility>

namespace wininfer {

enum class StatusCode {
    Ok = 0,
    InvalidArgument,
    IoError,
    ParseError,
    UnsupportedFormat,
    OutOfMemory,
    BoundsError,
    IntegrityError,
    NotImplemented,
    InternalError
};

class Status {
public:
    Status() = default;
    Status(StatusCode code, std::string message)
        : code_(code), message_(std::move(message)) {}

    static Status ok() { return Status(); }
    static Status error(StatusCode code, std::string msg) {
        return Status(code, std::move(msg));
    }

    bool is_ok() const noexcept { return code_ == StatusCode::Ok; }
    explicit operator bool() const noexcept { return is_ok(); }

    StatusCode code() const noexcept { return code_; }
    const std::string& message() const noexcept { return message_; }
    std::string to_string() const;

private:
    StatusCode code_ = StatusCode::Ok;
    std::string message_;
};

template <typename T>
class Result {
public:
    Result(const T& value) : has_value_(true), value_(value) {}
    Result(T&& value) : has_value_(true), value_(std::move(value)) {}
    Result(Status status) : has_value_(false), status_(std::move(status)) {}

    bool is_ok() const noexcept { return has_value_; }
    explicit operator bool() const noexcept { return has_value_; }

    const T& value() const& { return value_; }
    T& value() & { return value_; }
    T&& value() && { return std::move(value_); }
    const Status& status() const noexcept { return status_; }

private:
    bool has_value_ = false;
    T value_{};
    Status status_;
};

}  // namespace wininfer
