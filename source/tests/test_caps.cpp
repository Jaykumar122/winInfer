// Test #23: wininfer_test_caps
// Spawns `wininfer_cli caps` and verifies valid JSON fields reported by the engine.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <iostream>
#include <string>
#include <vector>

namespace {

bool fail(const std::string& msg) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
}

bool run_caps(const std::string& exe_path, std::string& out, DWORD& exit_code) {
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE stdout_rd = INVALID_HANDLE_VALUE;
    HANDLE stdout_wr = INVALID_HANDLE_VALUE;
    if (!CreatePipe(&stdout_rd, &stdout_wr, &sa, 0)) return false;
    if (!SetHandleInformation(stdout_rd, HANDLE_FLAG_INHERIT, 0)) return false;

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = stdout_wr;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION pi{};
    std::string cmdline = "\"" + exe_path + "\" caps";
    std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back('\0');

    const BOOL ok = CreateProcessA(
        nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
    CloseHandle(stdout_wr);
    if (!ok) {
        CloseHandle(stdout_rd);
        return false;
    }

    char buf[1024];
    DWORD read = 0;
    while (ReadFile(stdout_rd, buf, sizeof(buf), &read, nullptr) && read > 0) {
        out.append(buf, buf + read);
    }
    CloseHandle(stdout_rd);

    WaitForSingleObject(pi.hProcess, 5000);
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: wininfer_test_caps <wininfer_cli.exe>\n";
        return 2;
    }
    std::string out;
    DWORD exit_code = 99;
    if (!run_caps(argv[1], out, exit_code)) {
        return fail("CreateProcess failed") ? 0 : 1;
    }
    if (exit_code != 0) {
        return fail("non-zero exit code") ? 0 : 1;
    }
    const std::vector<std::string> required = {
        "\"engine_version\":",
        "\"architectures\":[\"qwen4exp\"]",
        "\"tensor_types_by_role\":{",
        "\"max_context\":",
        "\"kv_bytes_per_token_fp32\":",
        "\"features\":[",
        "\"serve_ndjson\"",
    };
    for (const auto& needle : required) {
        if (out.find(needle) == std::string::npos) {
            return fail("missing field " + needle + " in: " + out) ? 0 : 1;
        }
    }
    if (out.front() != '{' || out.find('}') == std::string::npos) {
        return fail("output is not a JSON object: " + out) ? 0 : 1;
    }
    std::cout << "[PASS] wininfer_test_caps: " << out;
    return 0;
}
