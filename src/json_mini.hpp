#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace m5gemma {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::unordered_map<std::string, JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> data = nullptr;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<JsonArray>(data); }
    bool is_object() const { return std::holds_alternative<JsonObject>(data); }

    bool as_bool() const { return std::get<bool>(data); }
    double as_double() const { return std::get<double>(data); }
    int64_t as_int() const { return static_cast<int64_t>(std::get<double>(data)); }
    uint64_t as_uint() const { return static_cast<uint64_t>(std::get<double>(data)); }
    const std::string& as_string() const { return std::get<std::string>(data); }
    const JsonArray& as_array() const { return std::get<JsonArray>(data); }
    const JsonObject& as_object() const { return std::get<JsonObject>(data); }

    bool contains(const std::string& key) const {
        if (!is_object()) return false;
        return as_object().find(key) != as_object().end();
    }

    const JsonValue& at(const std::string& key) const {
        return as_object().at(key);
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : s_(src), p_(0) {}

    void skip_ws() {
        while (p_ < s_.size()) {
            char c = s_[p_];
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') {
                ++p_;
            } else {
                break;
            }
        }
    }

    char peek() {
        skip_ws();
        if (p_ >= s_.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return s_[p_];
    }

    void expect(char expected) {
        skip_ws();
        if (p_ >= s_.size() || s_[p_] != expected) {
            throw std::runtime_error(std::string("Expected '") + expected + "' in JSON");
        }
        ++p_;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t parse_hex4() {
        if (p_ + 4 > s_.size()) throw std::runtime_error("Truncated \\uXXXX escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("Invalid hex in \\uXXXX escape");
        }
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (p_ >= s_.size()) throw std::runtime_error("Truncated escape");
                char e = s_[p_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (p_ + 2 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                                p_ += 2;
                                uint32_t lo = parse_hex4();
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        out.push_back(e);
                        break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    double parse_number() {
        skip_ws();
        const char* start = s_.data() + p_;
        char* end = nullptr;
        double val = std::strtod(start, &end);
        if (end == start) throw std::runtime_error("Invalid JSON number");
        p_ = static_cast<size_t>(end - s_.data());
        return val;
    }

    int64_t parse_int64() {
        skip_ws();
        bool neg = false;
        if (p_ < s_.size() && s_[p_] == '-') { neg = true; ++p_; }
        int64_t val = 0;
        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') {
            val = val * 10 + (s_[p_++] - '0');
        }
        return neg ? -val : val;
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++p_;
            if (peek() == '}') { ++p_; return; }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                char nxt = peek();
                if (nxt == ',') { ++p_; continue; }
                if (nxt == '}') { ++p_; break; }
                throw std::runtime_error("Invalid object while skipping JSON");
            }
        } else if (c == '[') {
            ++p_;
            if (peek() == ']') { ++p_; return; }
            while (true) {
                skip_value();
                char nxt = peek();
                if (nxt == ',') { ++p_; continue; }
                if (nxt == ']') { ++p_; break; }
                throw std::runtime_error("Invalid array while skipping JSON");
            }
        } else if (c == 't') {
            p_ += 4;
        } else if (c == 'f') {
            p_ += 5;
        } else if (c == 'n') {
            p_ += 4;
        } else {
            (void)parse_number();
        }
    }

    JsonValue parse_value() {
        char c = peek();
        JsonValue v;
        if (c == '"') {
            v.data = parse_string();
        } else if (c == '{') {
            ++p_;
            JsonObject obj;
            if (peek() == '}') {
                ++p_;
                v.data = std::move(obj);
                return v;
            }
            while (true) {
                std::string key = parse_string();
                expect(':');
                obj.emplace(std::move(key), parse_value());
                char nxt = peek();
                if (nxt == ',') { ++p_; continue; }
                if (nxt == '}') { ++p_; break; }
                throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
            v.data = std::move(obj);
        } else if (c == '[') {
            ++p_;
            JsonArray arr;
            if (peek() == ']') {
                ++p_;
                v.data = std::move(arr);
                return v;
            }
            while (true) {
                arr.push_back(parse_value());
                char nxt = peek();
                if (nxt == ',') { ++p_; continue; }
                if (nxt == ']') { ++p_; break; }
                throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
            v.data = std::move(arr);
        } else if (c == 't') {
            if (s_.substr(p_, 4) != "true") throw std::runtime_error("Invalid literal");
            p_ += 4;
            v.data = true;
        } else if (c == 'f') {
            if (s_.substr(p_, 5) != "false") throw std::runtime_error("Invalid literal");
            p_ += 5;
            v.data = false;
        } else if (c == 'n') {
            if (s_.substr(p_, 4) != "null") throw std::runtime_error("Invalid literal");
            p_ += 4;
            v.data = nullptr;
        } else {
            v.data = parse_number();
        }
        return v;
    }

    size_t pos() const { return p_; }

private:
    std::string_view s_;
    size_t p_;
};

inline JsonValue parse_json(std::string_view src) {
    JsonParser parser(src);
    return parser.parse_value();
}

}  // namespace m5gemma
