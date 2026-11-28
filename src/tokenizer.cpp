#include "tokenizer.hpp"
#include "json_mini.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace m5gemma {

namespace {

inline uint64_t pair_key(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

// Length of next UTF-8 codepoint starting at s[pos]
inline size_t utf8_char_len(const std::string& s, size_t pos) {
    uint8_t c = static_cast<uint8_t>(s[pos]);
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return std::min<size_t>(2, s.size() - pos);
    if ((c & 0xF0) == 0xE0) return std::min<size_t>(3, s.size() - pos);
    if ((c & 0xF8) == 0xF0) return std::min<size_t>(4, s.size() - pos);
    return 1;
}

inline bool decode_utf8_codepoint(const std::string& s, size_t pos,
                                 uint32_t& codepoint, size_t& length) {
    if (pos >= s.size()) return false;
    const uint8_t c0 = static_cast<uint8_t>(s[pos]);
    length = utf8_char_len(s, pos);
    if (length == 1) {
        codepoint = c0;
        return true;
    }
    codepoint = c0 & ((length == 2) ? 0x1Fu : (length == 3) ? 0x0Fu : 0x07u);
    for (size_t i = 1; i < length; ++i) {
        const uint8_t c = static_cast<uint8_t>(s[pos + i]);
        if ((c & 0xC0u) != 0x80u) return false;
        codepoint = (codepoint << 6) | (c & 0x3Fu);
    }
    return true;
}

inline bool python_strip_space(uint32_t cp) {
    if (cp < 0x80u) return (cp >= 0x09u && cp <= 0x0Du) || (cp >= 0x1Cu && cp <= 0x20u);
    return cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
           (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u ||
           cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

}  // namespace

void Gemma4Tokenizer::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("Failed to open tokenizer.json: " + path);
    size_t file_size = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::string raw(file_size, '\0');
    if (!ifs.read(raw.data(), static_cast<std::streamsize>(file_size))) {
        throw std::runtime_error("Failed to read tokenizer.json");
    }

    JsonParser parser(raw);
    parser.expect('{');

    // Reserve expected Gemma 4 sizes to avoid rehashing 32MB structures
    piece_to_id_.reserve(280000);
    merge_ranks_.reserve(600000);

    bool first_top = true;
    while (true) {
        char c = parser.peek();
        if (c == '}') {
            parser.expect('}');
            break;
        }
        if (!first_top) parser.expect(',');
        first_top = false;

        std::string key = parser.parse_string();
        parser.expect(':');

        if (key == "added_tokens") {
            JsonValue arr = parser.parse_value();
            for (const auto& item : arr.as_array()) {
                SpecialToken st;
                st.id = static_cast<int32_t>(item.at("id").as_int());
                st.content = item.at("content").as_string();
                st.special = item.contains("special") ? item.at("special").as_bool() : false;
                special_tokens_.push_back(std::move(st));
            }
        } else if (key == "model") {
            parser.expect('{');
            bool first_m = true;
            while (true) {
                char mc = parser.peek();
                if (mc == '}') {
                    parser.expect('}');
                    break;
                }
                if (!first_m) parser.expect(',');
                first_m = false;

                std::string mkey = parser.parse_string();
                parser.expect(':');

                if (mkey == "vocab") {
                    parser.expect('{');
                    int32_t max_id = 0;
                    std::vector<std::pair<int32_t, std::string>> entries;
                    entries.reserve(265000);

                    bool first_v = true;
                    while (true) {
                        char vc = parser.peek();
                        if (vc == '}') {
                            parser.expect('}');
                            break;
                        }
                        if (!first_v) parser.expect(',');
                        first_v = false;

                        std::string piece = parser.parse_string();
                        parser.expect(':');
                        int32_t id = static_cast<int32_t>(parser.parse_int64());
                        if (id > max_id) max_id = id;
                        entries.emplace_back(id, std::move(piece));
                    }

                    id_to_piece_.assign(static_cast<size_t>(max_id) + 1, "");
                    for (auto& [id, piece] : entries) {
                        if (id >= 0 && static_cast<size_t>(id) < id_to_piece_.size()) {
                            piece_to_id_.emplace(piece, id);
                            id_to_piece_[static_cast<size_t>(id)] = std::move(piece);
                        }
                    }
                } else if (mkey == "merges") {
                    parser.expect('[');
                    uint32_t rank = 0;
                    bool first_mg = true;
                    while (true) {
                        char gc = parser.peek();
                        if (gc == ']') {
                            parser.expect(']');
                            break;
                        }
                        if (!first_mg) parser.expect(',');
                        first_mg = false;

                        std::string a, b;
                        if (parser.peek() == '[') {
                            parser.expect('[');
                            a = parser.parse_string();
                            parser.expect(',');
                            b = parser.parse_string();
                            parser.expect(']');
                        } else {
                            std::string s = parser.parse_string();
                            size_t sp = s.find(' ');
                            if (sp != std::string::npos) {
                                a = s.substr(0, sp);
                                b = s.substr(sp + 1);
                            }
                        }

                        auto ita = piece_to_id_.find(a);
                        auto itb = piece_to_id_.find(b);
                        if (ita != piece_to_id_.end() && itb != piece_to_id_.end()) {
                            merge_ranks_.emplace(pair_key(ita->second, itb->second), rank);
                        }
                        ++rank;
                    }
                } else {
                    parser.skip_value();
                }
            }
        } else {
            parser.skip_value();
        }
    }

    // Ensure special tokens are in id_to_piece_ and sorted longest-first
    for (const auto& st : special_tokens_) {
        if (st.id >= 0 && static_cast<size_t>(st.id) >= id_to_piece_.size()) {
            id_to_piece_.resize(static_cast<size_t>(st.id) + 1);
        }
        if (st.id >= 0) {
            id_to_piece_[static_cast<size_t>(st.id)] = st.content;
            piece_to_id_[st.content] = st.id;
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const SpecialToken& a, const SpecialToken& b) {
                  return a.content.size() > b.content.size();
              });

    // Map <0x00> .. <0xFF> byte fallback tokens
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        auto it = piece_to_id_.find(buf);
        byte_token_ids_[b] = (it != piece_to_id_.end()) ? it->second : unk_id_;
    }
}

std::string Gemma4Tokenizer::format_chat_prompt(const std::string& user_prompt,
                                                bool enable_thinking) const {
    std::string out = "<bos>";
    if (enable_thinking) {
        out += "<|turn>system\n<|think|><turn|>\n";
    }
    out += "<|turn>user\n";
    out += user_prompt;
    out += "<turn|>\n<|turn>model\n";
    if (!enable_thinking) {
        out += "<|channel>thought\n<channel|>";
    }
    return out;
}

std::string Gemma4Tokenizer::format_multimodal_chat_prompt(
    const std::string& user_prompt,
    const std::vector<std::pair<bool, uint32_t>>& media_runs,
    bool enable_thinking) const {
    if (media_runs.empty()) return format_chat_prompt(user_prompt, enable_thinking);
    size_t first = 0;
    size_t last = user_prompt.size();
    while (first < last) {
        uint32_t cp = 0;
        size_t length = 0;
        if (!decode_utf8_codepoint(user_prompt, first, cp, length) || !python_strip_space(cp)) break;
        first += length;
    }
    while (last > first) {
        size_t start = last - 1;
        while (start > first && (static_cast<uint8_t>(user_prompt[start]) & 0xC0u) == 0x80u) --start;
        uint32_t cp = 0;
        size_t length = 0;
        if (!decode_utf8_codepoint(user_prompt, start, cp, length) || start + length != last ||
            !python_strip_space(cp)) break;
        last = start;
    }
    const std::string trimmed_prompt = user_prompt.substr(first, last - first);
    std::string out = "<bos>";
    if (enable_thinking) out += "<|turn>system\n<|think|>\n<turn|>\n";
    out += "<|turn>user\n";
    for (const auto& [is_image, count] : media_runs) {
        if (count == 0) continue;
        out += is_image ? "<|image>" : "<|audio>";
        const char* soft = is_image ? "<|image|>" : "<|audio|>";
        for (uint32_t i = 0; i < count; ++i) out += soft;
        out += is_image ? "<image|>" : "<audio|>";
    }
    out += trimmed_prompt;
    out += "<turn|>\n<|turn>model\n";
    if (!enable_thinking) out += "<|channel>thought\n<channel|>";
    return out;
}

void Gemma4Tokenizer::encode_segment(const std::string& segment,
                                     std::vector<int32_t>& out) const {
    if (segment.empty()) return;

    // Normalizer: replace ASCII space ' ' with SentencePiece meta-space '▁' (\xE2\x96\x81)
    std::string norm;
    norm.reserve(segment.size() + 16);
    for (char c : segment) {
        if (c == ' ') {
            norm.append("\xE2\x96\x81");
        } else {
            norm.push_back(c);
        }
    }

    // Initial symbol list (UTF-8 codepoints, with byte fallback if missing from vocab)
    struct Node {
        int32_t id;
        int32_t prev;
        int32_t next;
        bool alive;
    };
    std::vector<Node> nodes;
    nodes.reserve(norm.size());

    size_t pos = 0;
    while (pos < norm.size()) {
        size_t len = utf8_char_len(norm, pos);
        std::string ch = norm.substr(pos, len);
        auto it = piece_to_id_.find(ch);
        if (it != piece_to_id_.end()) {
            int32_t idx = static_cast<int32_t>(nodes.size());
            nodes.push_back({it->second, idx - 1, idx + 1, true});
        } else {
            for (size_t k = 0; k < len; ++k) {
                uint8_t b = static_cast<uint8_t>(norm[pos + k]);
                int32_t idx = static_cast<int32_t>(nodes.size());
                nodes.push_back({byte_token_ids_[b], idx - 1, idx + 1, true});
            }
        }
        pos += len;
    }
    if (nodes.empty()) return;
    nodes.back().next = -1;

    struct Candidate {
        uint32_t rank;
        int32_t left;
        int32_t right;
        int32_t left_id;
        int32_t right_id;
        bool operator>(const Candidate& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pq;

    auto push_pair = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        auto it = merge_ranks_.find(pair_key(nodes[l].id, nodes[r].id));
        if (it != merge_ranks_.end()) {
            pq.push({it->second, l, r, nodes[l].id, nodes[r].id});
        }
    };

    for (int32_t i = 0; i + 1 < static_cast<int32_t>(nodes.size()); ++i) {
        push_pair(i, i + 1);
    }

    while (!pq.empty()) {
        Candidate top = pq.top();
        pq.pop();
        int32_t l = top.left;
        int32_t r = top.right;
        if (!nodes[l].alive || !nodes[r].alive) continue;
        if (nodes[l].next != r) continue;
        if (nodes[l].id != top.left_id || nodes[r].id != top.right_id) continue;

        std::string merged = id_to_piece_[static_cast<size_t>(nodes[l].id)] +
                             id_to_piece_[static_cast<size_t>(nodes[r].id)];
        auto it = piece_to_id_.find(merged);
        if (it == piece_to_id_.end()) continue;

        nodes[l].id = it->second;
        nodes[r].alive = false;
        int32_t rn = nodes[r].next;
        nodes[l].next = rn;
        if (rn >= 0) nodes[rn].prev = l;

        if (nodes[l].prev >= 0) push_pair(nodes[l].prev, l);
        if (nodes[l].next >= 0) push_pair(l, nodes[l].next);
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (nodes[cur].alive) {
            out.push_back(nodes[cur].id);
        }
    }
}

std::vector<int32_t> Gemma4Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    size_t seg_start = 0;

    while (pos < text.size()) {
        bool matched = false;
        for (const auto& st : special_tokens_) {
            if (!st.content.empty() &&
                pos + st.content.size() <= text.size() &&
                text.compare(pos, st.content.size(), st.content) == 0) {
                if (pos > seg_start) {
                    encode_segment(text.substr(seg_start, pos - seg_start), out);
                }
                out.push_back(st.id);
                pos += st.content.size();
                seg_start = pos;
                matched = true;
                break;
            }
        }
        if (!matched) ++pos;
    }

    if (seg_start < text.size()) {
        encode_segment(text.substr(seg_start), out);
    }
    return out;
}

std::string Gemma4Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return "";
    const std::string& p = id_to_piece_[static_cast<size_t>(id)];

    // Byte fallback token <0xXX>
    if (p.size() == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        int hi = hex(p[3]);
        int lo = hex(p[4]);
        if (hi >= 0 && lo >= 0) {
            return std::string(1, static_cast<char>((hi << 4) | lo));
        }
    }

    // Replace SentencePiece '▁' (\xE2\x96\x81) with ASCII space
    std::string out;
    out.reserve(p.size());
    for (size_t i = 0; i < p.size();) {
        if (i + 2 < p.size() &&
            static_cast<uint8_t>(p[i]) == 0xE2 &&
            static_cast<uint8_t>(p[i + 1]) == 0x96 &&
            static_cast<uint8_t>(p[i + 2]) == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(p[i]);
            ++i;
        }
    }
    return out;
}

std::string Gemma4Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id);
    }
    return out;
}

}  // namespace m5gemma
