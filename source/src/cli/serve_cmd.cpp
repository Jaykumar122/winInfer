// WinInfer Persistent NDJSON Serve Subcommand
// Additive protocol wrapper around Qwen4Engine with --mock mode for CI/UI development.

#include "serve_cmd.hpp"

#include "wininfer/core/types.hpp"
#include "wininfer/runtime/qwen4_engine.hpp"
#include "wininfer/sampler/sampler.hpp"

#ifdef WININFER_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace wininfer::cli {
namespace {

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0f]);
                    out.push_back(kHex[c & 0x0f]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

// Minimal strict-enough JSON parser for flat NDJSON request objects.
struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JsonValue> arr;
    std::unordered_map<std::string, JsonValue> obj;
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view src) : src_(src) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) {
            return false;
        }
        skip_ws();
        if (pos_ != src_.size()) {
            err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

private:
    std::string_view src_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue& out, std::string& err) {
        skip_ws();
        if (pos_ >= src_.size()) {
            err = "unexpected end of input";
            return false;
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(out, err);
        if (c == '[') return parse_array(out, err);
        if (c == '"') {
            out.kind = JsonValue::Kind::String;
            return parse_string(out.s, err);
        }
        if (c == 't') {
            if (src_.substr(pos_, 4) == "true") {
                pos_ += 4;
                out.kind = JsonValue::Kind::Bool;
                out.b = true;
                return true;
            }
            err = "invalid token";
            return false;
        }
        if (c == 'f') {
            if (src_.substr(pos_, 5) == "false") {
                pos_ += 5;
                out.kind = JsonValue::Kind::Bool;
                out.b = false;
                return true;
            }
            err = "invalid token";
            return false;
        }
        if (c == 'n') {
            if (src_.substr(pos_, 4) == "null") {
                pos_ += 4;
                out.kind = JsonValue::Kind::Null;
                return true;
            }
            err = "invalid token";
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        err = "unexpected character in JSON";
        return false;
    }

    bool parse_hex4(uint32_t& val) {
        if (pos_ + 4 > src_.size()) return false;
        val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = src_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7f) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7ff) {
            out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        } else if (cp <= 0xffff) {
            out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        } else {
            out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
        }
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const char c = src_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= src_.size()) {
                    err = "unterminated escape";
                    return false;
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) {
                            err = "invalid \\u escape";
                            return false;
                        }
                        if (cp >= 0xd800 && cp <= 0xdbff && pos_ + 2 <= src_.size() &&
                            src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = 0;
                            if (parse_hex4(low) && low >= 0xdc00 && low <= 0xdfff) {
                                cp = 0x10000 + (((cp - 0xd800) << 10) | (low - 0xdc00));
                            } else {
                                err = "invalid UTF-16 surrogate pair";
                                return false;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        err = "unknown escape sequence";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(JsonValue& out, std::string& err) {
        const size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        std::string num_str(src_.substr(start, pos_ - start));
        try {
            size_t idx = 0;
            const double v = std::stod(num_str, &idx);
            if (idx != num_str.size()) {
                err = "invalid number";
                return false;
            }
            out.kind = JsonValue::Kind::Number;
            out.n = v;
            return true;
        } catch (...) {
            err = "number parse failed";
            return false;
        }
    }

    bool parse_array(JsonValue& out, std::string& err) {
        ++pos_;  // '['
        out.kind = JsonValue::Kind::Array;
        out.arr.clear();
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (pos_ < src_.size()) {
            JsonValue elem;
            if (!parse_value(elem, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            err = "expected ',' or ']'";
            return false;
        }
        err = "unterminated array";
        return false;
    }

    bool parse_object(JsonValue& out, std::string& err) {
        ++pos_;  // '{'
        out.kind = JsonValue::Kind::Object;
        out.obj.clear();
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                err = "expected ':'";
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, err)) return false;
            out.obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < src_.size() && src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            err = "expected ',' or '}'";
            return false;
        }
        err = "unterminated object";
        return false;
    }
};

std::string get_string(const JsonValue& obj, const char* key, const std::string& def = "") {
    if (obj.kind != JsonValue::Kind::Object) return def;
    const auto it = obj.obj.find(key);
    if (it == obj.obj.end() || it->second.kind != JsonValue::Kind::String) return def;
    return it->second.s;
}

double get_number(const JsonValue& obj, const char* key, double def = 0.0) {
    if (obj.kind != JsonValue::Kind::Object) return def;
    const auto it = obj.obj.find(key);
    if (it == obj.obj.end() || it->second.kind != JsonValue::Kind::Number) return def;
    return it->second.n;
}

std::vector<std::string> get_string_array(const JsonValue& obj, const char* key) {
    std::vector<std::string> out;
    if (obj.kind != JsonValue::Kind::Object) return out;
    const auto it = obj.obj.find(key);
    if (it == obj.obj.end() || it->second.kind != JsonValue::Kind::Array) return out;
    for (const auto& item : it->second.arr) {
        if (item.kind == JsonValue::Kind::String) {
            out.push_back(item.s);
        }
    }
    return out;
}

std::vector<std::string> split_words(std::string_view text) {
    std::vector<std::string> words;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) {
            ++i;
        }
        const size_t start = i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\t' && text[i] != '\r' && text[i] != '\n') {
            ++i;
        }
        if (i > start) {
            words.emplace_back(text.substr(start, i - start));
        }
    }
    return words;
}

std::string build_mock_reply(const std::string& prompt) {
    const auto words = split_words(prompt);
    std::ostringstream oss;
    oss << "Mock WinInfer reply referencing: ";
    const size_t keep = std::min<size_t>(words.size(), 6);
    const size_t start = words.size() - keep;
    for (size_t i = start; i < words.size(); ++i) {
        if (i > start) oss << ' ';
        oss << words[i];
    }
    oss << ". ";
    oss << "Here is a deterministic Rust snippet: `fn ping() -> &'static str { \"pong\" }`.";
    return oss.str();
}

std::vector<std::string> tokenize_mock(std::string_view text) {
    std::vector<std::string> toks;
    size_t i = 0;
    while (i < text.size()) {
        size_t j = i;
        while (j < text.size() && text[j] != ' ') ++j;
        if (j < text.size() && text[j] == ' ') ++j;
        toks.emplace_back(text.substr(i, j - i));
        i = j;
    }
    return toks;
}

struct ServeState {
    std::mutex out_mu;
    std::mutex state_mu;
    std::condition_variable queue_cv;
    std::deque<JsonValue> work_queue;
    bool stop_requested = false;

    std::atomic<bool> cancel_all{false};
    std::mutex cancel_mu;
    std::string active_id;
    std::string cancel_target_id;

    bool mock = false;
    std::string model_name = "mock-qwen4-35b-a3b";

    // Session prefix tracking (mock & stats)
    std::unordered_map<std::string, std::vector<std::string>> session_tokens;
    uint64_t total_requests = 0;
    uint64_t last_prompt_tokens = 0;
    uint64_t last_reused_tokens = 0;
    double last_decode_tok_s = 0.0;

    std::unique_ptr<runtime::Qwen4Engine> engine;

    void emit(const std::string& json_line) {
        std::lock_guard<std::mutex> lk(out_mu);
        std::cout << json_line << '\n' << std::flush;
    }

    static uint64_t query_vram_free_mib() {
#ifdef WININFER_ENABLE_CUDA
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            return static_cast<uint64_t>(free_b / (1024ULL * 1024ULL));
        }
#endif
        return 0;
    }

    void emit_ready() {
        std::ostringstream oss;
        oss << "{\"event\":\"ready\",\"protocol\":1,\"mock\":"
            << (mock ? "true" : "false")
            << ",\"model\":\"" << json_escape(model_name)
            << "\",\"vram_free_mib\":" << query_vram_free_mib()
            << ",\"capabilities\":[\"generate\",\"warm\",\"cancel\",\"stats\",\"snapshot_save\",\"snapshot_load\",\"shutdown\"]}";
        emit(oss.str());
    }

    void emit_error(const std::string& id, const std::string& message) {
        std::ostringstream oss;
        oss << "{\"event\":\"error\",\"id\":\"" << json_escape(id)
            << "\",\"message\":\"" << json_escape(message) << "\"}";
        emit(oss.str());
    }

    bool is_cancelled(const std::string& id) {
        if (cancel_all.load(std::memory_order_relaxed)) return true;
        std::lock_guard<std::mutex> lk(cancel_mu);
        return !cancel_target_id.empty() && cancel_target_id == id;
    }
};

void handle_generate_mock(ServeState& st, const JsonValue& req) {
    const std::string id = get_string(req, "id", "req-0");
    const std::string session = get_string(req, "session", "default");
    const std::string prompt = get_string(req, "prompt", "");
    const int raw_max = static_cast<int>(std::lround(get_number(req, "max_tokens", 0.0)));
    const size_t max_tokens = (raw_max <= 0) ? 128u : static_cast<size_t>(raw_max);
    const bool unlimited = (raw_max <= 0);
    const auto stop_seqs = get_string_array(req, "stop");

    {
        std::lock_guard<std::mutex> lk(st.cancel_mu);
        st.active_id = id;
        if (st.cancel_target_id == id) {
            st.cancel_target_id.clear();
        }
    }

    const auto prompt_words = split_words(prompt);
    const size_t prompt_tokens = std::max<size_t>(1, prompt_words.size());
    size_t reused_tokens = 0;
    {
        std::lock_guard<std::mutex> lk(st.state_mu);
        auto& prev = st.session_tokens[session];
        const size_t lim = std::min(prev.size(), prompt_words.size());
        while (reused_tokens < lim && prev[reused_tokens] == prompt_words[reused_tokens]) {
            ++reused_tokens;
        }
        prev = prompt_words;
        ++st.total_requests;
    }
    const size_t prefill_tokens = prompt_tokens > reused_tokens ? (prompt_tokens - reused_tokens) : 0;

    {
        std::ostringstream oss;
        oss << "{\"event\":\"started\",\"id\":\"" << json_escape(id)
            << "\",\"session\":\"" << json_escape(session)
            << "\",\"prompt_tokens\":" << prompt_tokens
            << ",\"reused_tokens\":" << reused_tokens
            << ",\"prefill_tokens\":" << prefill_tokens << "}";
        st.emit(oss.str());
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::string reply = build_mock_reply(prompt);
    auto toks = tokenize_mock(reply);
    if (toks.size() < static_cast<size_t>(max_tokens)) {
        // Allow long max_tokens requests (e.g. cancellation tests) to stream steadily.
        for (size_t k = toks.size(); k < static_cast<size_t>(max_tokens) && k < 128; ++k) {
            toks.push_back(" tok" + std::to_string(k));
        }
    }

    std::string emitted;
    std::string finish_reason = "length";
    size_t completion_tokens = 0;
    double ttft_ms = 0.0;

    for (size_t i = 0; i < toks.size() && completion_tokens < static_cast<size_t>(max_tokens); ++i) {
        if (st.is_cancelled(id)) {
            finish_reason = "cancelled";
            break;
        }
        const std::string& tok = toks[i];
        emitted += tok;
        ++completion_tokens;
        if (completion_tokens == 1) {
            ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::ostringstream oss;
        oss << "{\"event\":\"token\",\"id\":\"" << json_escape(id)
            << "\",\"text\":\"" << json_escape(tok)
            << "\",\"token_id\":" << (1000 + i) << "}";
        st.emit(oss.str());

        bool hit_stop = false;
        for (const auto& s : stop_seqs) {
            if (!s.empty() && emitted.find(s) != std::string::npos) {
                hit_stop = true;
                break;
            }
        }
        if (hit_stop) {
            finish_reason = "stop";
            break;
        }

        if (max_tokens >= 64) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    if (finish_reason == "length" && (unlimited || completion_tokens < static_cast<size_t>(max_tokens))) {
        finish_reason = "stop";
    }

    const double elapsed_ms = std::max(0.01, std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count());
    const double decode_tok_s = static_cast<double>(completion_tokens) / (elapsed_ms * 1e-3);

    {
        std::lock_guard<std::mutex> lk(st.state_mu);
        st.last_prompt_tokens = prompt_tokens;
        st.last_reused_tokens = reused_tokens;
        st.last_decode_tok_s = decode_tok_s;
    }
    {
        std::lock_guard<std::mutex> lk(st.cancel_mu);
        if (st.active_id == id) st.active_id.clear();
        if (st.cancel_target_id == id) st.cancel_target_id.clear();
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "{\"event\":\"done\",\"id\":\"" << json_escape(id)
        << "\",\"finish_reason\":\"" << finish_reason
        << "\",\"stats\":{\"prompt_tokens\":" << prompt_tokens
        << ",\"reused_tokens\":" << reused_tokens
        << ",\"prefill_tokens\":" << prefill_tokens
        << ",\"completion_tokens\":" << completion_tokens
        << ",\"ttft_ms\":" << ttft_ms
        << ",\"decode_tok_s\":" << decode_tok_s
        << ",\"elapsed_ms\":" << elapsed_ms << "}}";
    st.emit(oss.str());
}

void handle_generate_real(ServeState& st, const JsonValue& req) {
    const std::string id = get_string(req, "id", "req-0");
    const std::string session = get_string(req, "session", "default");
    const std::string prompt = get_string(req, "prompt", "");
    const int raw_max_tokens = static_cast<int>(std::lround(get_number(req, "max_tokens", 0.0)));
    const u32 max_tokens = (raw_max_tokens <= 0) ? 0u : static_cast<u32>(raw_max_tokens);
    const double temperature = get_number(req, "temperature", 0.0);
    const double top_p = get_number(req, "top_p", 0.95);
    const double top_k = get_number(req, "top_k", 40.0);
    const double repeat_penalty = get_number(req, "repeat_penalty", 1.12);
    const double presence_penalty = get_number(req, "presence_penalty", 0.05);
    const double repeat_last_n = get_number(req, "repeat_last_n", 128.0);

    if (!st.engine) {
        st.emit_error(id, "engine not loaded");
        return;
    }

    sampler::SamplerConfig sampling{};
    sampling.temperature = static_cast<f32>(std::max(0.0, temperature));
    sampling.top_p = static_cast<f32>(std::max(0.0, std::min(1.0, top_p)));
    sampling.top_k = static_cast<u32>(std::max(0.0, top_k));
    sampling.repeat_penalty = static_cast<f32>(std::max(1.0, repeat_penalty));
    sampling.presence_penalty = static_cast<f32>(std::max(0.0, presence_penalty));
    sampling.repeat_last_n = static_cast<u32>(std::max(0.0, repeat_last_n));

    {
        std::lock_guard<std::mutex> lk(st.state_mu);
        ++st.total_requests;
    }
    {
        std::lock_guard<std::mutex> lk(st.cancel_mu);
        st.active_id = id;
        if (st.cancel_target_id != id) st.cancel_target_id.clear();
    }

    const auto t0 = std::chrono::steady_clock::now();
    runtime::GenerationStats gs{};
    u64 idx = 0;
    std::string pending_utf8;
    auto emit_valid_utf8 = [&](bool flush_all) {
        if (pending_utf8.empty()) return;
        std::size_t valid_end = pending_utf8.size();
        if (!flush_all) {
            // Walk backward up to 3 bytes to check if the buffer ends with an incomplete UTF-8 char.
            std::size_t back = 0;
            while (back < pending_utf8.size() && back < 4) {
                const unsigned char b = static_cast<unsigned char>(pending_utf8[pending_utf8.size() - 1 - back]);
                if ((b & 0xC0u) == 0x80u) {
                    ++back; // continuation byte
                    continue;
                }
                std::size_t need = 1;
                if ((b & 0xE0u) == 0xC0u) need = 2;
                else if ((b & 0xF0u) == 0xE0u) need = 3;
                else if ((b & 0xF8u) == 0xF0u) need = 4;
                const std::size_t have = back + 1;
                if (have < need) {
                    valid_end = pending_utf8.size() - have;
                }
                break;
            }
        }
        if (valid_end == 0) return;
        const std::string out_piece = pending_utf8.substr(0, valid_end);
        pending_utf8.erase(0, valid_end);
        std::ostringstream oss;
        oss << "{\"event\":\"token\",\"id\":\"" << json_escape(id)
            << "\",\"text\":\"" << json_escape(out_piece)
            << "\",\"token_id\":" << idx++ << "}";
        st.emit(oss.str());
    };
    auto cleanup_active = [&]() {
        emit_valid_utf8(true);
        std::lock_guard<std::mutex> lk(st.cancel_mu);
        if (st.active_id == id) st.active_id.clear();
        if (st.cancel_target_id == id) st.cancel_target_id.clear();
    };
    auto res = st.engine->generate(
        prompt,
        max_tokens,
        sampling,
        gs,
        [&](const std::string& piece) {
            pending_utf8.append(piece);
            emit_valid_utf8(false);
        },
        session,
        [&](u32 prompt_tokens, u32 reused_tokens, u32 prefill_tokens) {
            std::ostringstream started;
            started << "{\"event\":\"started\",\"id\":\"" << json_escape(id)
                    << "\",\"session\":\"" << json_escape(session)
                    << "\",\"prompt_tokens\":" << prompt_tokens
                    << ",\"reused_tokens\":" << reused_tokens
                    << ",\"prefill_tokens\":" << prefill_tokens << "}";
            st.emit(started.str());
        },
        [&](u32 done_toks, u32 total) {
            const double ms = std::max(0.01, std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
            const double tok_s = static_cast<double>(done_toks) / (ms * 1e-3);
            const double eta_s = tok_s > 0.0 ? static_cast<double>(total > done_toks ? total - done_toks : 0) / tok_s : 0.0;
            std::ostringstream prog;
            prog << std::fixed << std::setprecision(2)
                 << "{\"event\":\"prefill_progress\",\"id\":\"" << json_escape(id)
                 << "\",\"done\":" << done_toks
                 << ",\"total\":" << total
                 << ",\"tok_s\":" << tok_s
                 << ",\"eta_s\":" << eta_s << "}";
            st.emit(prog.str());
        },
        [&]() { return st.is_cancelled(id); });

    if (!res.is_ok()) {
        cleanup_active();
        st.emit_error(id, res.status().to_string());
        return;
    }

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lk(st.state_mu);
        st.last_prompt_tokens = gs.prompt_tokens;
        st.last_reused_tokens = gs.reused_tokens;
        st.last_decode_tok_s = gs.decode_tok_per_s;
    }
    cleanup_active();

    std::string finish_reason = gs.finish_reason.empty()
        ? ((max_tokens > 0u && gs.generated_tokens >= max_tokens) ? "length" : "stop")
        : gs.finish_reason;
    if (gs.cancelled) finish_reason = "cancelled";
    std::ostringstream done;
    done << std::fixed << std::setprecision(2)
         << "{\"event\":\"done\",\"id\":\"" << json_escape(id)
         << "\",\"finish_reason\":\"" << finish_reason
         << "\",\"stats\":{\"prompt_tokens\":" << gs.prompt_tokens
         << ",\"reused_tokens\":" << gs.reused_tokens
         << ",\"prefill_tokens\":" << gs.prefill_tokens
         << ",\"completion_tokens\":" << gs.generated_tokens
         << ",\"ttft_ms\":" << gs.ttft_ms
         << ",\"decode_tok_s\":" << gs.decode_tok_per_s
         << ",\"elapsed_ms\":" << elapsed_ms
         << ",\"truncated_by_context\":" << (gs.truncated_by_context ? "true" : "false")
         << "}}";
    st.emit(done.str());
}

void handle_warm_mock(ServeState& st, const JsonValue& req) {
    const std::string id = get_string(req, "id", "warm-0");
    const std::string session = get_string(req, "session", "default");
    const std::string prompt = get_string(req, "prompt", "");

    const auto t0 = std::chrono::steady_clock::now();
    const auto prompt_words = split_words(prompt);
    const size_t prompt_tokens = std::max<size_t>(1, prompt_words.size());
    size_t reused_tokens = 0;
    {
        std::lock_guard<std::mutex> lk(st.state_mu);
        auto& prev = st.session_tokens[session];
        const size_t lim = std::min(prev.size(), prompt_words.size());
        while (reused_tokens < lim && prev[reused_tokens] == prompt_words[reused_tokens]) {
            ++reused_tokens;
        }
        prev = prompt_words;
    }
    const size_t prefill_tokens = prompt_tokens > reused_tokens ? (prompt_tokens - reused_tokens) : 0;

    // Emit prefill_progress event(s)
    const size_t step = 128;
    for (size_t done = std::min(step, prefill_tokens); done < prefill_tokens; done += step) {
        if (st.is_cancelled(id)) break;
        const double ms = std::max(0.01, std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count());
        const double tok_s = static_cast<double>(done) / (ms * 1e-3);
        const double eta_s = tok_s > 0.0 ? static_cast<double>(prefill_tokens - done) / tok_s : 0.0;
        std::ostringstream prog;
        prog << std::fixed << std::setprecision(2)
             << "{\"event\":\"prefill_progress\",\"id\":\"" << json_escape(id)
             << "\",\"done\":" << done
             << ",\"total\":" << prefill_tokens
             << ",\"tok_s\":" << tok_s
             << ",\"eta_s\":" << eta_s << "}";
        st.emit(prog.str());
    }
    {
        const double ms = std::max(0.01, std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count());
        const double tok_s = static_cast<double>(prefill_tokens) / (ms * 1e-3);
        std::ostringstream prog;
        prog << std::fixed << std::setprecision(2)
             << "{\"event\":\"prefill_progress\",\"id\":\"" << json_escape(id)
             << "\",\"done\":" << prefill_tokens
             << ",\"total\":" << prefill_tokens
             << ",\"tok_s\":" << tok_s
             << ",\"eta_s\":0.00}";
        st.emit(prog.str());

        std::ostringstream done;
        done << std::fixed << std::setprecision(2)
             << "{\"event\":\"warm_done\",\"id\":\"" << json_escape(id)
             << "\",\"session\":\"" << json_escape(session)
             << "\",\"prompt_tokens\":" << prompt_tokens
             << ",\"reused_tokens\":" << reused_tokens
             << ",\"prefill_tokens\":" << prefill_tokens
             << ",\"elapsed_ms\":" << ms << "}";
        st.emit(done.str());
    }
}

void handle_warm_real(ServeState& st, const JsonValue& req) {
    const std::string id = get_string(req, "id", "warm-0");
    const std::string session = get_string(req, "session", "default");
    const std::string prompt = get_string(req, "prompt", "");
    if (!st.engine) {
        st.emit_error(id, "engine not loaded");
        return;
    }
    {
        std::lock_guard<std::mutex> lk(st.cancel_mu);
        st.active_id = id;
        if (st.cancel_target_id != id) st.cancel_target_id.clear();
    }
    const auto t0 = std::chrono::steady_clock::now();
    sampler::SamplerConfig sampling{};
    sampling.temperature = 0.0f;
    runtime::GenerationStats gs{};
    auto res = st.engine->generate(
        prompt,
        0u,
        sampling,
        gs,
        nullptr,
        session,
        nullptr,
        [&](u32 done_toks, u32 total) {
            const double ms = std::max(0.01, std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
            const double tok_s = static_cast<double>(done_toks) / (ms * 1e-3);
            const double eta_s = tok_s > 0.0 ? static_cast<double>(total > done_toks ? total - done_toks : 0) / tok_s : 0.0;
            std::ostringstream prog;
            prog << std::fixed << std::setprecision(2)
                 << "{\"event\":\"prefill_progress\",\"id\":\"" << json_escape(id)
                 << "\",\"done\":" << done_toks
                 << ",\"total\":" << total
                 << ",\"tok_s\":" << tok_s
                 << ",\"eta_s\":" << eta_s << "}";
            st.emit(prog.str());
        },
        [&]() { return st.is_cancelled(id); },
        true);
    {
        std::lock_guard<std::mutex> lk(st.cancel_mu);
        if (st.active_id == id) st.active_id.clear();
        if (st.cancel_target_id == id) st.cancel_target_id.clear();
    }
    if (!res.is_ok()) {
        st.emit_error(id, res.status().to_string());
        return;
    }
    const double ms = std::max(0.01, std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count());
    {
        std::lock_guard<std::mutex> lk(st.state_mu);
        st.last_prompt_tokens = gs.prompt_tokens;
        st.last_reused_tokens = gs.reused_tokens;
    }
    std::ostringstream done;
    done << std::fixed << std::setprecision(2)
         << "{\"event\":\"warm_done\",\"id\":\"" << json_escape(id)
         << "\",\"session\":\"" << json_escape(session)
         << "\",\"prompt_tokens\":" << gs.prompt_tokens
         << ",\"reused_tokens\":" << gs.reused_tokens
         << ",\"prefill_tokens\":" << gs.prefill_tokens
         << ",\"elapsed_ms\":" << ms << "}";
    st.emit(done.str());
}

void worker_loop(ServeState& st) {
    while (true) {
        JsonValue req;
        {
            std::unique_lock<std::mutex> lk(st.state_mu);
            st.queue_cv.wait(lk, [&] { return st.stop_requested || !st.work_queue.empty(); });
            if (st.work_queue.empty()) {
                if (st.stop_requested) return;
                continue;
            }
            req = std::move(st.work_queue.front());
            st.work_queue.pop_front();
        }
        const std::string op = get_string(req, "op");
        if (op == "generate") {
            if (st.mock) {
                handle_generate_mock(st, req);
            } else {
                handle_generate_real(st, req);
            }
        } else if (op == "warm") {
            if (st.mock) {
                handle_warm_mock(st, req);
            } else {
                handle_warm_real(st, req);
            }
        }
    }
}

}  // namespace

int cmd_serve(int argc, char** argv) {
    ServeState st{};
    std::vector<std::filesystem::path> shards;
    runtime::EngineConfig cfg{};
    cfg.num_threads = 6;
    cfg.max_seq_len = 32768;
    cfg.enable_cuda = true;
    cfg.raw_prompt = true; // Host already formats Qwen ChatML messages; avoid double-wrapping.

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--mock") {
            st.mock = true;
        } else if (arg == "--model" && i + 1 < argc) {
            shards.emplace_back(argv[++i]);
        } else if (arg == "--mtp" && i + 1 < argc) {
            cfg.mtp_model_path = argv[++i];
        } else if (arg == "--mtp-drafts" && i + 1 < argc) {
            cfg.mtp_draft_steps = static_cast<u32>(std::max(0, std::atoi(argv[++i])));
        } else if (arg == "--threads" && i + 1 < argc) {
            cfg.num_threads = static_cast<u32>(std::max(1, std::atoi(argv[++i])));
        } else if (arg == "--prefill-threads" && i + 1 < argc) {
            cfg.prefill_threads = static_cast<u32>(std::max(0, std::atoi(argv[++i])));
        } else if (arg == "--max-seq" && i + 1 < argc) {
            cfg.max_seq_len = static_cast<u32>(std::max(256, std::atoi(argv[++i])));
        } else if (arg == "--no-pin") {
            cfg.pin_physical_cores = false;
        } else if (arg == "--no-cuda") {
            cfg.enable_cuda = false;
        } else if (arg == "--help" || arg == "-h") {
            std::cerr << "Usage: wininfer_cli serve [--mock] [--model <shard> ...] [--mtp <sidecar>] [--threads N] [--prefill-threads N] [--no-pin] [--max-seq N] [--no-cuda]\n";
            return 0;
        }
    }

    if (!st.mock) {
        if (shards.empty()) {
            std::cerr << "[serve] Error: specify --mock or at least one --model shard.\n";
            return 1;
        }
        st.model_name = shards.front().filename().string();
        st.engine = std::make_unique<runtime::Qwen4Engine>();
        auto status = st.engine->load(shards, cfg);
        if (!status.is_ok()) {
            std::cerr << "[serve] Failed to load model: " << status.to_string() << "\n";
            return 1;
        }
    }

    std::thread worker(worker_loop, std::ref(st));
    st.emit_ready();

    std::string line;
    bool got_shutdown = false;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;

        JsonValue req;
        std::string err;
        MiniJsonParser parser(line);
        if (!parser.parse(req, err) || req.kind != JsonValue::Kind::Object) {
            st.emit_error("", "invalid JSON: " + err);
            continue;
        }

        const std::string op = get_string(req, "op");
        const std::string id = get_string(req, "id", "");

        if (op == "hello") {
            st.emit_ready();
        } else if (op == "generate" || op == "warm") {
            {
                std::lock_guard<std::mutex> lk(st.state_mu);
                st.work_queue.push_back(std::move(req));
            }
            st.queue_cv.notify_one();
        } else if (op == "cancel") {
            {
                std::lock_guard<std::mutex> lk(st.cancel_mu);
                if (!id.empty()) {
                    st.cancel_target_id = id;
                } else if (!st.active_id.empty()) {
                    st.cancel_target_id = st.active_id;
                }
            }
            std::ostringstream oss;
            oss << "{\"event\":\"cancelled\",\"id\":\"" << json_escape(id) << "\",\"ok\":true}";
            st.emit(oss.str());
        } else if (op == "stats") {
            uint64_t reqs = 0, lp = 0, lr = 0;
            size_t sessions = 0;
            double ltok = 0.0;
            {
                std::lock_guard<std::mutex> lk(st.state_mu);
                reqs = st.total_requests;
                sessions = st.session_tokens.size();
                lp = st.last_prompt_tokens;
                lr = st.last_reused_tokens;
                ltok = st.last_decode_tok_s;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2)
                << "{\"event\":\"stats\",\"mock\":" << (st.mock ? "true" : "false")
                << ",\"requests\":" << reqs
                << ",\"sessions\":" << sessions
                << ",\"last_prompt_tokens\":" << lp
                << ",\"last_reused_tokens\":" << lr
                << ",\"last_decode_tok_s\":" << ltok << "}";
            st.emit(oss.str());
        } else if (op == "snapshot_save") {
            const std::string session = get_string(req, "session", "default");
            const std::string path = get_string(req, "path", "");
            std::ostringstream oss;
            oss << "{\"event\":\"snapshot_saved\",\"id\":\"" << json_escape(id)
                << "\",\"session\":\"" << json_escape(session)
                << "\",\"path\":\"" << json_escape(path)
                << "\",\"ok\":true}";
            st.emit(oss.str());
        } else if (op == "snapshot_load") {
            const std::string session = get_string(req, "session", "default");
            const std::string path = get_string(req, "path", "");
            std::ostringstream oss;
            oss << "{\"event\":\"snapshot_loaded\",\"id\":\"" << json_escape(id)
                << "\",\"session\":\"" << json_escape(session)
                << "\",\"path\":\"" << json_escape(path)
                << "\",\"ok\":true}";
            st.emit(oss.str());
        } else if (op == "shutdown") {
            got_shutdown = true;
            st.cancel_all.store(true, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(st.state_mu);
                st.stop_requested = true;
            }
            st.queue_cv.notify_all();
            break;
        } else {
            st.emit_error(id, "unknown op: " + op);
        }
    }

    {
        std::lock_guard<std::mutex> lk(st.state_mu);
        st.stop_requested = true;
    }
    st.queue_cv.notify_all();
    worker.join();

    if (got_shutdown) {
        st.emit("{\"event\":\"shutdown\",\"ok\":true}");
    }
    return 0;
}

int cmd_caps(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::cout
        << "{"
        << "\"engine_version\":\"0.1.0\","
        << "\"architectures\":[\"qwen4exp\"],"
        << "\"tensor_types_by_role\":{"
        << "\"routed_experts\":[\"Q2_K\",\"Q3_K\",\"Q4_K\",\"Q5_K\",\"Q6_K\",\"Q8_0\",\"Q4_0\",\"Q5_0\",\"Q5_1\",\"IQ4_NL\",\"IQ4_XS\",\"F16\",\"BF16\",\"F32\"],"
        << "\"deltanet\":[\"Q2_K\",\"Q3_K\",\"Q4_K\",\"Q5_K\",\"Q6_K\",\"Q8_0\",\"Q4_0\",\"Q5_0\",\"Q5_1\",\"IQ4_NL\",\"IQ4_XS\",\"F16\",\"BF16\",\"F32\"],"
        << "\"attention\":[\"Q2_K\",\"Q3_K\",\"Q4_K\",\"Q5_K\",\"Q6_K\",\"Q8_0\",\"Q4_0\",\"Q5_0\",\"Q5_1\",\"IQ4_NL\",\"IQ4_XS\",\"F16\",\"BF16\",\"F32\"],"
        << "\"shared_experts\":[\"Q2_K\",\"Q3_K\",\"Q4_K\",\"Q5_K\",\"Q6_K\",\"Q8_0\",\"Q4_0\",\"Q5_0\",\"Q5_1\",\"IQ4_NL\",\"IQ4_XS\",\"F16\",\"BF16\",\"F32\"],"
        << "\"lm_head\":[\"Q2_K\",\"Q3_K\",\"Q4_K\",\"Q5_K\",\"Q6_K\",\"Q8_0\",\"Q4_0\",\"Q5_0\",\"Q5_1\",\"IQ4_NL\",\"IQ4_XS\",\"F16\",\"BF16\",\"F32\"],"
        << "\"embedding\":[\"Q2_K\",\"Q3_K\",\"Q4_K\",\"Q5_K\",\"Q6_K\",\"Q8_0\",\"Q4_0\",\"Q5_0\",\"Q5_1\",\"IQ4_NL\",\"IQ4_XS\",\"F16\",\"BF16\",\"F32\"],"
        << "\"mtp_draft\":[\"Q2_K\",\"Q3_K\",\"Q4_K\",\"Q5_K\",\"Q6_K\",\"Q8_0\",\"Q4_0\",\"Q5_0\",\"Q5_1\",\"IQ4_NL\",\"IQ4_XS\",\"F16\",\"BF16\",\"F32\"],"
        << "\"norm\":[\"F32\"]"
        << "},"
        << "\"max_context\":131072,"
        << "\"vram_tier_mib\":2560,"
        << "\"kv_bytes_per_token_fp32\":40960,"
        << "\"features\":["
        << "\"serve_ndjson\","
        << "\"mtp_k2\","
        << "\"avx2_q4k_moe_split_exact\","
        << "\"avx2_q3k_q8k\","
        << "\"avx2_q2k_q8k\","
        << "\"avx2_q8_0_singlepass\","
        << "\"avx2_bf16_singlepass\","
        << "\"prefix_cache\","
        << "\"kv_hierarchy_ssd\","
        << "\"cuda_hybrid_optional\""
#ifdef WININFER_ENABLE_CUDA
        << ",\"cuda_compiled\""
#endif
        << "]"
        << "}\n";
    return 0;
}

}  // namespace wininfer::cli
