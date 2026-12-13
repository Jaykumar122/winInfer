#pragma once
// Owner: Agent D (Qwen4 Architecture and MoE)

#include "wininfer/core/status.hpp"
#include "wininfer/core/types.hpp"
#include "wininfer/gguf/gguf_parser.hpp"

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace wininfer::tokenizer {

struct ChatMessage {
    std::string role;
    std::string content;
};

class BpeTokenizer {
public:
    static Result<BpeTokenizer> from_gguf(const GgufFile& gguf);
    static Result<BpeTokenizer> from_gguf_model_set(const GgufModelSet& model_set);

    static Result<BpeTokenizer> from_vocab(
        std::vector<std::string> tokens,
        std::vector<std::string> merges,
        std::vector<i32> token_types = {},
        u32 bos_token_id = 0,
        u32 eos_token_id = 0,
        u32 pad_token_id = 0,
        u32 unk_token_id = 0,
        bool add_bos_token = false);

    u32 vocab_size() const noexcept { return static_cast<u32>(tokens_.size()); }
    u32 bos_token_id() const noexcept { return bos_token_id_; }
    u32 eos_token_id() const noexcept { return eos_token_id_; }
    u32 pad_token_id() const noexcept { return pad_token_id_; }
    u32 unk_token_id() const noexcept { return unk_token_id_; }
    bool add_bos_token() const noexcept { return add_bos_token_; }

    bool is_special_token(u32 token_id) const noexcept;
    std::optional<u32> find_token_id(std::string_view token) const noexcept;
    std::string_view token_text(u32 token_id) const noexcept;

    std::vector<u32> encode(std::string_view text, bool add_bos = false) const;
    std::string decode(const u32* tokens, std::size_t count, bool skip_special_tokens = false) const;
    std::string decode(const std::vector<u32>& tokens, bool skip_special_tokens = false) const {
        return decode(tokens.data(), tokens.size(), skip_special_tokens);
    }

    std::string format_chatml(
        const std::vector<ChatMessage>& messages,
        bool add_generation_prompt = true) const;

private:
    void init_byte_tables();
    void encode_segment(std::string_view segment, std::vector<u32>& out) const;
    void bpe_word(std::string_view raw_word, std::vector<u32>& out) const;

    std::vector<std::string> tokens_;
    std::vector<i32> token_types_;
    std::unordered_map<std::string, u32> token_to_id_;
    std::unordered_map<std::string, u32> merge_ranks_;
    std::vector<std::pair<std::string, u32>> special_tokens_;

    std::array<std::string, 256> byte_to_gpt2_;
    std::unordered_map<u32, u8> gpt2_cp_to_byte_;

    u32 bos_token_id_ = 0;
    u32 eos_token_id_ = 0;
    u32 pad_token_id_ = 0;
    u32 unk_token_id_ = 0;
    bool add_bos_token_ = false;
};

}  // namespace wininfer::tokenizer
