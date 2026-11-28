#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace m5gemma {

struct SpecialToken {
    std::string content;
    int32_t id;
    bool special;
};

class Gemma4Tokenizer {
public:
    void load(const std::string& tokenizer_json_path);

    // Encodes raw text (handles special tokens + SentencePiece/BPE + byte fallback)
    std::vector<int32_t> encode(const std::string& text) const;

    // Formats single-turn user prompt using canonical Gemma 4 chat template
    std::string format_chat_prompt(const std::string& user_prompt, bool enable_thinking = false) const;

    // Builds the user content for an ordered list of image/audio soft-token runs.
    // The caller expands one soft-token marker per produced media vector.
    std::string format_multimodal_chat_prompt(const std::string& user_prompt,
                                               const std::vector<std::pair<bool, uint32_t>>& media_runs,
                                               bool enable_thinking = false) const;

    // Decodes a single token piece to UTF-8 bytes (handles ▁ -> space and <0xXX> byte fallback)
    std::string decode_token(int32_t id) const;

    // Decodes a sequence of tokens
    std::string decode(const std::vector<int32_t>& ids) const;

    bool is_eos(int32_t id) const {
        return id == 1 || id == 106 || id == 50;
    }

    bool is_special(int32_t id) const {
        for (const auto& token : special_tokens_)
            if (token.id == id && token.special) return true;
        return false;
    }

    size_t vocab_size() const { return id_to_piece_.size(); }

private:
    void encode_segment(const std::string& segment, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, uint32_t> merge_ranks_;  // (uint64_t(a)<<32)|b -> rank
    std::vector<SpecialToken> special_tokens_;            // sorted by descending length
    int32_t byte_token_ids_[256] = {};
    int32_t unk_id_ = 3;
};

}  // namespace m5gemma
