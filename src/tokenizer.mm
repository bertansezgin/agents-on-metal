#import <Foundation/Foundation.h>

#include "tokenizer.hpp"

#include <climits>

struct Tokenizer::Impl {
    std::unordered_map<std::string, int> ids, ranks;
    std::vector<std::string> bytes;      // every token as raw bytes
    std::vector<std::string> special;    // longest first
    std::string letter[256];             // the printable stand-in GPT-2 vocabularies use for each byte
    NSRegularExpression* words;
};

Tokenizer::Tokenizer(const Gguf& f) : m(std::make_unique<Impl>()) {
    std::unordered_map<std::string, uint8_t> back;
    for (int b = 0, extra = 256; b < 256; b++) {
        bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        int c = plain ? b : extra++;
        m->letter[b] = c < 128 ? std::string(1, char(c)) : std::string{char(0xC0 | c >> 6), char(0x80 | (c & 63))};
        back[m->letter[b]] = uint8_t(b);
    }
    for (size_t i = 0; i < f.tokens.size(); i++) {
        const std::string& t = f.tokens[i];
        m->ids[t] = int(i);
        bool control = i < f.token_types.size() && (f.token_types[i] == 3 || f.token_types[i] == 4);
        std::string raw;
        if (control) {
            m->special.push_back(raw = t);
        } else {
            for (size_t p = 0; p < t.size();) {
                size_t n = (t[p] & 0x80) ? 2 : 1;
                auto it = back.find(t.substr(p, n));
                if (it == back.end()) { raw = t; break; }
                raw += char(it->second);
                p += n;
            }
        }
        m->bytes.push_back(raw);
    }
    std::sort(m->special.begin(), m->special.end(), [](auto& a, auto& b) { return a.size() > b.size(); });
    for (size_t i = 0; i < f.merges.size(); i++) m->ranks[f.merges[i]] = int(i);
    m->words = [NSRegularExpression regularExpressionWithPattern:
        @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" options:0 error:nil];
}
Tokenizer::~Tokenizer() = default;

int Tokenizer::id(const std::string& t) const {
    auto it = m->ids.find(t);
    return it == m->ids.end() ? -1 : it->second;
}
std::string Tokenizer::decode(int t) const { return t >= 0 && t < int(m->bytes.size()) ? m->bytes[t] : ""; }

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    auto word = [&](const char* s, size_t n) {
        std::vector<std::string> p;
        for (size_t i = 0; i < n; i++) p.push_back(m->letter[uint8_t(s[i])]);
        while (p.size() > 1) {
            int low = INT_MAX;
            size_t at = 0;
            for (size_t i = 0; i + 1 < p.size(); i++) {
                auto it = m->ranks.find(p[i] + " " + p[i + 1]);
                if (it != m->ranks.end() && it->second < low) low = it->second, at = i;
            }
            if (low == INT_MAX) break;
            p[at] += p[at + 1];
            p.erase(p.begin() + at + 1);
        }
        for (auto& x : p) out.push_back(m->ids.at(x));
    };
    auto plain = [&](const std::string& s) {
        if (s.empty()) return;
        @autoreleasepool {
            NSString* t = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
            if (!t) throw std::runtime_error("text is not valid UTF-8");
            for (NSTextCheckingResult* r in [m->words matchesInString:t options:0 range:NSMakeRange(0, t.length)]) {
                const char* w = [t substringWithRange:r.range].UTF8String;
                word(w, strlen(w));
            }
        }
    };
    size_t from = 0;
    while (from < text.size()) {
        size_t at = std::string::npos;
        const std::string* which = nullptr;
        for (auto& s : m->special) {
            size_t p = text.find(s, from);
            if (p < at) at = p, which = &s;
        }
        plain(text.substr(from, at == std::string::npos ? std::string::npos : at - from));
        if (!which) break;
        out.push_back(m->ids.at(*which));
        from = at + which->size();
    }
    return out;
}
