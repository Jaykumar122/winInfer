// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <limits>
#include <utility>

namespace wininfer::tokenizer {

namespace {

void append_utf8_codepoint(u32 cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

bool decode_next_utf8(std::string_view s, std::size_t& pos, u32& cp) noexcept {
    if (pos >= s.size()) {
        return false;
    }
    const u8 b0 = static_cast<u8>(s[pos]);
    if (b0 < 0x80u) {
        cp = b0;
        ++pos;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const u8 b1 = static_cast<u8>(s[pos + 1]);
        cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
        pos += 2;
        return true;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const u8 b1 = static_cast<u8>(s[pos + 1]);
        const u8 b2 = static_cast<u8>(s[pos + 2]);
        cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
        pos += 3;
        return true;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        const u8 b1 = static_cast<u8>(s[pos + 1]);
        const u8 b2 = static_cast<u8>(s[pos + 2]);
        const u8 b3 = static_cast<u8>(s[pos + 3]);
        cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
        pos += 4;
        return true;
    }
    cp = b0;
    ++pos;
    return true;
}

std::string make_merge_key(std::string_view a, std::string_view b) {
    std::string key;
    key.reserve(a.size() + 1 + b.size());
    key.append(a);
    key.push_back('\0');
    key.append(b);
    return key;
}

enum class CharClass : u8 { kOther, kLetter, kMark, kNumber, kSpace, kNewline };

struct ClassRange {
    u32 first;
    u32 last;
    CharClass cls;
};

constexpr ClassRange kClassRanges[] = {
#include "unicode_categories.inc"
};

CharClass classify(u32 cp) noexcept {
    if (cp == '\r' || cp == '\n') return CharClass::kNewline;
    if ((cp >= 0x09u && cp <= 0x0Cu) || cp == 0x20u || cp == 0x85u || cp == 0xA0u || cp == 0x1680u ||
        (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu ||
        cp == 0x205Fu || cp == 0x3000u) {
        return CharClass::kSpace;
    }
    const auto* it = std::upper_bound(std::begin(kClassRanges), std::end(kClassRanges), cp,
                                      [](u32 v, const ClassRange& r) { return v < r.first; });
    if (it == std::begin(kClassRanges) || cp > (it - 1)->last) return CharClass::kOther;
    return (it - 1)->cls;
}

// Code points taken by an English contraction ('s, 'T, 're, ...) starting at s[pos], or 0.
std::size_t contraction_length(std::string_view s, std::size_t pos) noexcept {
    if (s[pos] != '\'') return 0;
    for (const std::string_view suffix : {"s", "t", "re", "ve", "m", "ll", "d"}) {
        if (pos + 1 + suffix.size() > s.size()) continue;
        bool match = true;
        for (std::size_t k = 0; k < suffix.size(); ++k) {
            match = match && std::tolower(static_cast<unsigned char>(s[pos + 1 + k])) == suffix[k];
        }
        if (match) return 1 + suffix.size();
    }
    return 0;
}

bool parse_hex_byte_token(std::string_view tok, u8& out_byte) noexcept {
    if (tok.size() != 6 || tok.substr(0, 3) != "<0x" || tok[5] != '>') {
        return false;
    }
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    const int hi = hex_val(tok[3]);
    const int lo = hex_val(tok[4]);
    if (hi < 0 || lo < 0) {
        return false;
    }
    out_byte = static_cast<u8>((hi << 4) | lo);
    return true;
}

template <typename LookupFn>
Result<BpeTokenizer> load_from_lookup(LookupFn&& lookup) {
    const GgufValue* tokens_val = lookup("tokenizer.ggml.tokens");
    if (tokens_val == nullptr) {
        return Status::error(StatusCode::ParseError, "Missing tokenizer.ggml.tokens in GGUF metadata");
    }
    const GgufArray* tokens_arr = tokens_val->as_array();
    if (tokens_arr == nullptr || tokens_arr->elements.empty()) {
        return Status::error(StatusCode::ParseError, "Invalid tokenizer.ggml.tokens array");
    }

    std::vector<std::string> tokens;
    tokens.reserve(tokens_arr->elements.size());
    for (const auto& elem : tokens_arr->elements) {
        const std::string* s = elem.as_string();
        if (s == nullptr) {
            return Status::error(StatusCode::ParseError, "Non-string entry in tokenizer.ggml.tokens");
        }
        tokens.push_back(*s);
    }

    std::vector<std::string> merges;
    if (const GgufValue* merges_val = lookup("tokenizer.ggml.merges")) {
        if (const GgufArray* merges_arr = merges_val->as_array()) {
            merges.reserve(merges_arr->elements.size());
            for (const auto& elem : merges_arr->elements) {
                if (const std::string* s = elem.as_string()) {
                    merges.push_back(*s);
                }
            }
        }
    }

    std::vector<i32> token_types;
    if (const GgufValue* types_val = lookup("tokenizer.ggml.token_type")) {
        if (const GgufArray* types_arr = types_val->as_array()) {
            token_types.reserve(types_arr->elements.size());
            for (const auto& elem : types_arr->elements) {
                if (auto i = elem.as_int()) {
                    token_types.push_back(static_cast<i32>(*i));
                } else if (auto u = elem.as_uint()) {
                    token_types.push_back(static_cast<i32>(*u));
                } else {
                    token_types.push_back(1);
                }
            }
        }
    }

    auto read_u32 = [&](std::string_view key, u32 fallback) -> u32 {
        if (const GgufValue* v = lookup(key)) {
            if (auto u = v->as_uint()) return static_cast<u32>(*u);
            if (auto i = v->as_int(); i && *i >= 0) return static_cast<u32>(*i);
        }
        return fallback;
    };

    const u32 bos = read_u32("tokenizer.ggml.bos_token_id", 0);
    const u32 eos = read_u32("tokenizer.ggml.eos_token_id", 0);
    const u32 pad = read_u32("tokenizer.ggml.pad_token_id", 0);
    const u32 unk = read_u32("tokenizer.ggml.unk_token_id", 0);

    bool add_bos = false;
    if (const GgufValue* v = lookup("tokenizer.ggml.add_bos_token")) {
        if (auto b = v->as_bool()) {
            add_bos = *b;
        }
    }

    return BpeTokenizer::from_vocab(
        std::move(tokens),
        std::move(merges),
        std::move(token_types),
        bos,
        eos,
        pad,
        unk,
        add_bos);
}

}  // namespace

void BpeTokenizer::init_byte_tables() {
    std::array<bool, 256> direct{};
    for (u32 b = 33; b <= 126; ++b) direct[b] = true;
    for (u32 b = 161; b <= 172; ++b) direct[b] = true;
    for (u32 b = 174; b <= 255; ++b) direct[b] = true;

    u32 extra = 0;
    gpt2_cp_to_byte_.clear();
    for (u32 b = 0; b < 256; ++b) {
        const u32 cp = direct[b] ? b : (256u + extra++);
        byte_to_gpt2_[b].clear();
        append_utf8_codepoint(cp, byte_to_gpt2_[b]);
        gpt2_cp_to_byte_[cp] = static_cast<u8>(b);
    }
}

Result<BpeTokenizer> BpeTokenizer::from_gguf(const GgufFile& gguf) {
    return load_from_lookup([&](std::string_view key) {
        return gguf.get_metadata(key);
    });
}

Result<BpeTokenizer> BpeTokenizer::from_gguf_model_set(const GgufModelSet& model_set) {
    return load_from_lookup([&](std::string_view key) {
        return model_set.get_metadata(key);
    });
}

Result<BpeTokenizer> BpeTokenizer::from_vocab(
    std::vector<std::string> tokens,
    std::vector<std::string> merges,
    std::vector<i32> token_types,
    u32 bos_token_id,
    u32 eos_token_id,
    u32 pad_token_id,
    u32 unk_token_id,
    bool add_bos_token) {
    if (tokens.empty()) {
        return Status::error(StatusCode::InvalidArgument, "BpeTokenizer::from_vocab: empty token list");
    }

    BpeTokenizer tok;
    tok.init_byte_tables();
    tok.tokens_ = std::move(tokens);
    tok.token_types_ = std::move(token_types);
    tok.bos_token_id_ = bos_token_id;
    tok.eos_token_id_ = eos_token_id;
    tok.pad_token_id_ = pad_token_id;
    tok.unk_token_id_ = unk_token_id;
    tok.add_bos_token_ = add_bos_token;

    tok.token_to_id_.reserve(tok.tokens_.size());
    for (u32 id = 0; id < static_cast<u32>(tok.tokens_.size()); ++id) {
        const std::string& text = tok.tokens_[id];
        tok.token_to_id_.emplace(text, id);

        bool is_special = false;
        if (id < tok.token_types_.size()) {
            const i32 tt = tok.token_types_[id];
            is_special = (tt == 3 || tt == 4);
        } else if (text.size() >= 5 && text.substr(0, 2) == "<|" && text.substr(text.size() - 2) == "|>") {
            is_special = true;
        }
        if (is_special && !text.empty()) {
            tok.special_tokens_.emplace_back(text, id);
        }
    }

    std::sort(
        tok.special_tokens_.begin(),
        tok.special_tokens_.end(),
        [](const auto& a, const auto& b) {
            return a.first.size() > b.first.size();
        });

    tok.merge_ranks_.reserve(merges.size());
    for (u32 rank = 0; rank < static_cast<u32>(merges.size()); ++rank) {
        const std::string& m = merges[rank];
        const std::size_t sp = m.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) {
            continue;
        }
        std::string key = make_merge_key(
            std::string_view(m).substr(0, sp),
            std::string_view(m).substr(sp + 1));
        tok.merge_ranks_.emplace(std::move(key), rank);
    }

    return tok;
}

bool BpeTokenizer::is_special_token(u32 token_id) const noexcept {
    if (token_id >= tokens_.size()) {
        return false;
    }
    if (token_id < token_types_.size()) {
        const i32 tt = token_types_[token_id];
        return tt == 3 || tt == 4;
    }
    const std::string& s = tokens_[token_id];
    return s.size() >= 5 && s.substr(0, 2) == "<|" && s.substr(s.size() - 2) == "|>";
}

std::optional<u32> BpeTokenizer::find_token_id(std::string_view token) const noexcept {
    auto it = token_to_id_.find(std::string(token));
    if (it == token_to_id_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::string_view BpeTokenizer::token_text(u32 token_id) const noexcept {
    if (token_id >= tokens_.size()) {
        return {};
    }
    return tokens_[token_id];
}

void BpeTokenizer::bpe_word(std::string_view raw_word, std::vector<u32>& out) const {
    if (raw_word.empty()) {
        return;
    }

    std::vector<std::string> symbols;
    symbols.reserve(raw_word.size());
    for (char ch : raw_word) {
        symbols.push_back(byte_to_gpt2_[static_cast<u8>(ch)]);
    }

    while (symbols.size() > 1) {
        u32 best_rank = (std::numeric_limits<u32>::max)();
        std::size_t best_idx = symbols.size();

        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            const std::string key = make_merge_key(symbols[i], symbols[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }

        if (best_idx >= symbols.size()) {
            break;
        }

        symbols[best_idx] += symbols[best_idx + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    for (const std::string& sym : symbols) {
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
            continue;
        }
        // Fallback: split symbol into individual bytes if unmerged symbol is not in vocab
        std::size_t pos = 0;
        while (pos < sym.size()) {
            u32 cp = 0;
            decode_next_utf8(sym, pos, cp);
            auto cp_it = gpt2_cp_to_byte_.find(cp);
            if (cp_it != gpt2_cp_to_byte_.end()) {
                const u8 b = cp_it->second;
                auto b_it = token_to_id_.find(byte_to_gpt2_[b]);
                if (b_it != token_to_id_.end()) {
                    out.push_back(b_it->second);
                    continue;
                }
            }
            out.push_back(unk_token_id_);
        }
    }
}

// Splits like the model's pretokenize_regex (tokenizer_config.json), then runs BPE on each piece:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|
// \s*[\r\n]+|\s+(?!\S)|\s+
// The pieces must match the training split: a different split gives token sequences the model never
// saw, which shows up as stray spaces in generated code ("SALES_ TAX_RATE").
void BpeTokenizer::encode_segment(std::string_view segment, std::vector<u32>& out) const {
    std::vector<CharClass> cls;
    std::vector<std::size_t> at;  // byte offset of each code point, plus the end
    cls.reserve(segment.size());
    at.reserve(segment.size() + 1);
    for (std::size_t pos = 0; pos < segment.size();) {
        at.push_back(pos);
        u32 cp = 0;
        decode_next_utf8(segment, pos, cp);
        cls.push_back(classify(cp));
    }
    at.push_back(segment.size());

    const std::size_t n = cls.size();
    auto is_word = [&](std::size_t i) {
        return i < n && (cls[i] == CharClass::kLetter || cls[i] == CharClass::kMark);
    };
    auto is_other = [&](std::size_t i) { return i < n && cls[i] == CharClass::kOther; };
    auto is_space = [&](std::size_t i) {
        return i < n && (cls[i] == CharClass::kSpace || cls[i] == CharClass::kNewline);
    };

    for (std::size_t i = 0; i < n;) {
        std::size_t end = i + contraction_length(segment, at[i]);
        if (end == i) {
            const bool can_lead = cls[i] != CharClass::kNewline && cls[i] != CharClass::kLetter &&
                                  cls[i] != CharClass::kNumber;
            if ((can_lead && is_word(i + 1)) || is_word(i)) {
                end = i + 1;
                while (is_word(end)) ++end;
            } else if (cls[i] == CharClass::kNumber) {
                end = i + 1;
            } else if (is_other(i) || (segment[at[i]] == ' ' && is_other(i + 1))) {
                end = i + 1;
                while (is_other(end)) ++end;
                while (end < n && cls[end] == CharClass::kNewline) ++end;
            } else {  // whitespace
                std::size_t run = i;
                std::size_t after_newline = 0;
                for (; is_space(run); ++run) {
                    if (cls[run] == CharClass::kNewline) after_newline = run + 1;
                }
                if (after_newline != 0) {
                    end = after_newline;
                } else {
                    // The last space of a run belongs to the word that follows it.
                    end = (run < n && run - i > 1) ? run - 1 : run;
                }
            }
        }
        bpe_word(segment.substr(at[i], at[end] - at[i]), out);
        i = end;
    }
}

std::vector<u32> BpeTokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<u32> out;
    if (add_bos || add_bos_token_) {
        out.push_back(bos_token_id_);
    }

    std::size_t pos = 0;
    std::size_t plain_start = 0;

    while (pos < text.size()) {
        bool matched_special = false;
        for (const auto& [sp_str, sp_id] : special_tokens_) {
            if (pos + sp_str.size() <= text.size() &&
                text.substr(pos, sp_str.size()) == sp_str) {
                if (pos > plain_start) {
                    encode_segment(text.substr(plain_start, pos - plain_start), out);
                }
                out.push_back(sp_id);
                pos += sp_str.size();
                plain_start = pos;
                matched_special = true;
                break;
            }
        }
        if (!matched_special) {
            ++pos;
        }
    }

    if (plain_start < text.size()) {
        encode_segment(text.substr(plain_start), out);
    }

    return out;
}

std::string BpeTokenizer::decode(const u32* tokens, std::size_t count, bool skip_special_tokens) const {
    std::string out;
    if (tokens == nullptr || count == 0) {
        return out;
    }

    for (std::size_t i = 0; i < count; ++i) {
        const u32 id = tokens[i];
        if (id >= tokens_.size()) {
            continue;
        }
        if (skip_special_tokens && is_special_token(id)) {
            continue;
        }

        const std::string& tok = tokens_[id];
        if (is_special_token(id)) {
            out.append(tok);
            continue;
        }

        u8 raw_byte = 0;
        if (parse_hex_byte_token(tok, raw_byte)) {
            out.push_back(static_cast<char>(raw_byte));
            continue;
        }

        std::size_t pos = 0;
        while (pos < tok.size()) {
            u32 cp = 0;
            decode_next_utf8(tok, pos, cp);
            auto it = gpt2_cp_to_byte_.find(cp);
            if (it != gpt2_cp_to_byte_.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                append_utf8_codepoint(cp, out);
            }
        }
    }

    return out;
}

std::string BpeTokenizer::format_chatml(
    const std::vector<ChatMessage>& messages,
    bool add_generation_prompt) const {
    std::string formatted;
    for (const auto& msg : messages) {
        formatted.append("<|im_start|>");
        formatted.append(msg.role);
        formatted.push_back('\n');
        formatted.append(msg.content);
        formatted.append("<|im_end|>\n");
    }
    if (add_generation_prompt) {
        formatted.append("<|im_start|>assistant\n");
    }
    return formatted;
}

}  // namespace wininfer::tokenizer
