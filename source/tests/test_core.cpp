// WinInfer Core Unit Tests
// Owner: Agent A (Architecture and Integration)

#include "test_assert.hpp"
#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/diagnostics/hardware_info.hpp"

#include <iostream>
#include <limits>

int main() {
    using namespace wininfer;

    // Checked arithmetic tests
    u64 out = 0;
    WININFER_CHECK(checked_mul_u64(1024, 1024, out) && out == 1048576ULL);
    WININFER_CHECK(!checked_mul_u64((std::numeric_limits<u64>::max)(), 2ULL, out));
    WININFER_CHECK(checked_add_u64(100, 200, out) && out == 300ULL);
    WININFER_CHECK(!checked_add_u64((std::numeric_limits<u64>::max)(), 1ULL, out));

    // Status & Result tests
    Status ok = Status::ok();
    WININFER_CHECK(ok.is_ok());
    Status err = Status::error(StatusCode::BoundsError, "out of bounds");
    WININFER_CHECK(!err.is_ok());
    WININFER_CHECK(err.code() == StatusCode::BoundsError);

    Result<int> r_ok(42);
    WININFER_CHECK(r_ok.is_ok() && r_ok.value() == 42);
    Result<int> r_err(Status::error(StatusCode::IoError, "disk fail"));
    WININFER_CHECK(!r_err.is_ok() && r_err.status().code() == StatusCode::IoError);

    // Hardware info query test
    auto hw = diag::query_hardware_info();
    WININFER_CHECK(hw.physical_cores >= 1);
    WININFER_CHECK(hw.logical_threads >= hw.physical_cores);
    WININFER_CHECK(hw.total_ram_bytes > 0);
    std::cout << "[PASS] wininfer_test_core\n" << diag::format_hardware_info(hw);
    return 0;
}
