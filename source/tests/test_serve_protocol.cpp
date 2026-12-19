// Test #21: wininfer_test_serve_protocol
// Spawns `wininfer_cli serve --mock`, sends NDJSON hello/generate/stats/cancel/shutdown,
// and verifies event sequence, prefix-reuse accounting, cancellation, and clean exit.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <chrono>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

bool fail(const std::string& msg) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
}

class ChildProcess {
public:
    HANDLE stdin_wr = INVALID_HANDLE_VALUE;
    HANDLE stdout_rd = INVALID_HANDLE_VALUE;
    PROCESS_INFORMATION pi{};
    std::string buf;

    ~ChildProcess() {
        close_stdin();
        if (stdout_rd != INVALID_HANDLE_VALUE) {
            CloseHandle(stdout_rd);
            stdout_rd = INVALID_HANDLE_VALUE;
        }
        if (pi.hProcess) {
            WaitForSingleObject(pi.hProcess, 5000);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
        }
    }

    bool start(const std::string& exe_path) {
        SECURITY_ATTRIBUTES sa{};
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;

        HANDLE stdin_rd = INVALID_HANDLE_VALUE;
        HANDLE stdout_wr = INVALID_HANDLE_VALUE;
        if (!CreatePipe(&stdin_rd, &stdin_wr, &sa, 0)) return false;
        if (!SetHandleInformation(stdin_wr, HANDLE_FLAG_INHERIT, 0)) return false;
        if (!CreatePipe(&stdout_rd, &stdout_wr, &sa, 0)) return false;
        if (!SetHandleInformation(stdout_rd, HANDLE_FLAG_INHERIT, 0)) return false;

        STARTUPINFOA si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = stdin_rd;
        si.hStdOutput = stdout_wr;
        si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

        std::string cmdline = "\"" + exe_path + "\" serve --mock";
        std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
        mutable_cmd.push_back('\0');

        const BOOL ok = CreateProcessA(
            nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);

        CloseHandle(stdin_rd);
        CloseHandle(stdout_wr);
        return ok != 0;
    }

    bool write_line(const std::string& line) {
        std::string data = line + "\n";
        DWORD written = 0;
        return WriteFile(stdin_wr, data.data(), static_cast<DWORD>(data.size()), &written, nullptr) &&
               written == data.size();
    }

    bool read_line(std::string& out) {
        while (true) {
            const size_t pos = buf.find('\n');
            if (pos != std::string::npos) {
                out = buf.substr(0, pos);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                buf.erase(0, pos + 1);
                return true;
            }
            char tmp[4096];
            DWORD read = 0;
            if (!ReadFile(stdout_rd, tmp, sizeof(tmp), &read, nullptr) || read == 0) {
                return false;
            }
            buf.append(tmp, read);
        }
    }

    void close_stdin() {
        if (stdin_wr != INVALID_HANDLE_VALUE) {
            CloseHandle(stdin_wr);
            stdin_wr = INVALID_HANDLE_VALUE;
        }
    }

    DWORD wait_exit() {
        if (!pi.hProcess) return 1;
        WaitForSingleObject(pi.hProcess, 5000);
        DWORD code = 1;
        GetExitCodeProcess(pi.hProcess, &code);
        return code;
    }
};

bool has(const std::string& line, const char* needle) {
    return line.find(needle) != std::string::npos;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: wininfer_test_serve_protocol <path-to-wininfer_cli.exe>\n";
        return 1;
    }

    ChildProcess child;
    if (!child.start(argv[1])) {
        return fail(std::string("failed to spawn ") + argv[1]) ? 0 : 1;
    }

    std::string line;
    // 1. Expect initial ready event
    if (!child.read_line(line) || !has(line, "\"event\":\"ready\"") || !has(line, "\"mock\":true")) {
        return fail("expected initial ready event, got: " + line) ? 0 : 1;
    }

    // 2. Send hello
    if (!child.write_line("{\"op\":\"hello\"}")) {
        return fail("failed to send hello") ? 0 : 1;
    }
    if (!child.read_line(line) || !has(line, "\"event\":\"ready\"")) {
        return fail("expected hello ready event, got: " + line) ? 0 : 1;
    }

    // 3. First generate on session s1
    if (!child.write_line("{\"op\":\"generate\",\"id\":\"g1\",\"session\":\"s1\",\"prompt\":\"hello rust editor world\",\"max_tokens\":12}")) {
        return fail("failed to send g1") ? 0 : 1;
    }
    if (!child.read_line(line) || !has(line, "\"event\":\"started\"") || !has(line, "\"id\":\"g1\"")) {
        return fail("expected started for g1, got: " + line) ? 0 : 1;
    }
    int g1_tokens = 0;
    bool g1_done = false;
    while (child.read_line(line)) {
        if (has(line, "\"event\":\"token\"") && has(line, "\"id\":\"g1\"")) {
            ++g1_tokens;
        } else if (has(line, "\"event\":\"done\"") && has(line, "\"id\":\"g1\"")) {
            g1_done = true;
            break;
        }
    }
    if (!g1_done || g1_tokens <= 0) {
        return fail("g1 did not stream tokens and complete cleanly") ? 0 : 1;
    }

    // 4. Second generate with shared prefix -> expect reused_tokens > 0
    if (!child.write_line("{\"op\":\"generate\",\"id\":\"g2\",\"session\":\"s1\",\"prompt\":\"hello rust editor world extra question\",\"max_tokens\":8}")) {
        return fail("failed to send g2") ? 0 : 1;
    }
    if (!child.read_line(line) || !has(line, "\"event\":\"started\"") || !has(line, "\"reused_tokens\":4")) {
        return fail("expected reused_tokens:4 for g2, got: " + line) ? 0 : 1;
    }
    while (child.read_line(line)) {
        if (has(line, "\"event\":\"done\"") && has(line, "\"id\":\"g2\"")) break;
    }

    // 5. Long generate + immediate cancel
    if (!child.write_line("{\"op\":\"generate\",\"id\":\"g3\",\"session\":\"s1\",\"prompt\":\"cancel test\",\"max_tokens\":120}")) {
        return fail("failed to send g3") ? 0 : 1;
    }
    if (!child.read_line(line) || !has(line, "\"event\":\"started\"")) {
        return fail("expected started for g3, got: " + line) ? 0 : 1;
    }
    if (!child.write_line("{\"op\":\"cancel\",\"id\":\"g3\"}")) {
        return fail("failed to send cancel") ? 0 : 1;
    }
    bool saw_cancel_ack = false;
    bool saw_g3_done = false;
    while (child.read_line(line)) {
        if (has(line, "\"event\":\"cancelled\"")) saw_cancel_ack = true;
        if (has(line, "\"event\":\"done\"") && has(line, "\"id\":\"g3\"")) {
            saw_g3_done = true;
            break;
        }
    }
    if (!saw_cancel_ack || !saw_g3_done) {
        return fail("did not observe cancel ack and done for g3") ? 0 : 1;
    }

    // 6. Stats & malformed JSON resilience
    if (!child.write_line("{\"op\":\"stats\"}")) return fail("failed to send stats") ? 0 : 1;
    if (!child.read_line(line) || !has(line, "\"event\":\"stats\"") || !has(line, "\"requests\":3")) {
        return fail("expected stats with requests:3, got: " + line) ? 0 : 1;
    }
    if (!child.write_line("{bad json")) return fail("failed to send bad json") ? 0 : 1;
    if (!child.read_line(line) || !has(line, "\"event\":\"error\"")) {
        return fail("expected error event for bad json, got: " + line) ? 0 : 1;
    }

    // 7. Shutdown
    if (!child.write_line("{\"op\":\"shutdown\"}")) return fail("failed to send shutdown") ? 0 : 1;
    if (!child.read_line(line) || !has(line, "\"event\":\"shutdown\"")) {
        return fail("expected shutdown ack, got: " + line) ? 0 : 1;
    }
    const DWORD code = child.wait_exit();
    if (code != 0) {
        return fail("expected exit code 0, got: " + std::to_string(code)) ? 0 : 1;
    }

    std::cout << "[PASS] wininfer_test_serve_protocol (g1_tokens=" << g1_tokens
              << ", prefix_reuse=4, cancel_ok=true, exit=0)\n";
    return 0;
}
