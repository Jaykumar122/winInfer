// WinInfer Status Implementation
// Owner: Agent A (Architecture and Integration)

#include "wininfer/core/status.hpp"

namespace wininfer {

std::string Status::to_string() const {
    if (is_ok()) {
        return "OK";
    }
    const char* name = "Unknown";
    switch (code_) {
        case StatusCode::Ok: name = "Ok"; break;
        case StatusCode::InvalidArgument: name = "InvalidArgument"; break;
        case StatusCode::IoError: name = "IoError"; break;
        case StatusCode::ParseError: name = "ParseError"; break;
        case StatusCode::UnsupportedFormat: name = "UnsupportedFormat"; break;
        case StatusCode::OutOfMemory: name = "OutOfMemory"; break;
        case StatusCode::BoundsError: name = "BoundsError"; break;
        case StatusCode::IntegrityError: name = "IntegrityError"; break;
        case StatusCode::NotImplemented: name = "NotImplemented"; break;
        case StatusCode::InternalError: name = "InternalError"; break;
    }
    return std::string(name) + ": " + message_;
}

}  // namespace wininfer
