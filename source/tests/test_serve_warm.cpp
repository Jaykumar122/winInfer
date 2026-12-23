// Test #22: wininfer_test_serve_warm
// Verifies C070 serve extensions: vram_free_mib in ready event, warm -> prefill_progress -> warm_done,
// and prefix reuse on a subsequent generate call.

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

bool has(const std::string& line, const char* needle) {
    return line.find(needle) != std::string::npos;
}

class ChildProcess {
public:
    HANDLE stdin_wr = INVALID_HANDLE_VALUE;
    HANDLE stdout_rd = INVALID_HANDLE_VALUE;
    PROCESS_INFORMATION pi{};
    std::string buf;

    ~ChildProcess() {
        if (stdin_wr != INVALID_HANDLE_VALUE) CloseHandle(stdin_wr);
        if (stdout_rd != INVALID_HANDLE_VALUE) CloseHandle(stdout_rd);
        if (pi.hProcess) {
            WaitForSingleObject(pi.hProcess, 5000);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
        }
    }

    bool start(const std::string& exe_path) {
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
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
        const BOOL ok = CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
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
            if (!ReadFile(stdout_rd, tmp, sizeof(tmp), &read, nullptr) || read == 0) return false;
            buf.append(tmp, read);
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: wininfer_test_serve_warm <wininfer_cli.exe>\n";
        return 1;
    }
    ChildProcess child;
    if (!child.start(argv[1])) {
        std::cerr << "[FAIL] failed to spawn child\n";
        return 1;
    }

    std::string line;
    if (!child.read_line(line) || !has(line, "\"event\":\"ready\"") || !has(line, "\"vram_free_mib\":")) {
        std::cerr << "[FAIL] expected ready with vram_free_mib, got: " << line << "\n";
        return 1;
    }

    // Build a 160-word prompt so warm emits multiple prefill_progress events
    std::string prompt;
    for (int i = 0; i < 160; ++i) {
        if (i) prompt.push_back(' ');
        prompt += "tok" + std::to_string(i);
    }

    if (!child.write_line("{\"op\":\"warm\",\"id\":\"w1\",\"session\":\"ws\",\"prompt\":\"" + prompt + "\"}")) {
        return 1;
    }
    int progress_events = 0;
    bool saw_warm_done = false;
    while (child.read_line(line)) {
        if (has(line, "\"event\":\"prefill_progress\"") && has(line, "\"id\":\"w1\"")) {
            ++progress_events;
        } else if (has(line, "\"event\":\"warm_done\"") && has(line, "\"id\":\"w1\"") && has(line, "\"prefill_tokens\":160")) {
            saw_warm_done = true;
            break;
        }
    }
    if (!saw_warm_done || progress_events < 2) {
        std::cerr << "[FAIL] warm_done=" << saw_warm_done << " progress_events=" << progress_events << "\n";
        return 1;
    }

    // Follow-up generate should reuse all 160 warmed tokens
    if (!child.write_line("{\"op\":\"generate\",\"id\":\"g1\",\"session\":\"ws\",\"prompt\":\"" + prompt + " question\",\"max_tokens\":4}")) {
        return 1;
    }
    if (!child.read_line(line) || !has(line, "\"reused_tokens\":160") || !has(line, "\"prefill_tokens\":1")) {
        std::cerr << "[FAIL] expected reused_tokens:160 prefill_tokens:1, got: " << line << "\n";
        return 1;
    }
    while (child.read_line(line)) {
        if (has(line, "\"event\":\"done\"")) break;
    }

    child.write_line("{\"op\":\"shutdown\"}");
    child.read_line(line);

    std::cout << "[PASS] wininfer_test_serve_warm (progress_events=" << progress_events
              << ", reused_after_warm=160, prefill=1)\n";
    return 0;
}
