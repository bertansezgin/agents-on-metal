// Qwen's byte-level BPE, read from the model file.
#pragma once
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.hpp"

class Tokenizer {
public:
    explicit Tokenizer(const Gguf& file);
    ~Tokenizer();
    std::vector<int> encode(const std::string& text) const;  // special tokens such as <|im_start|> are recognised
    std::string decode(int token) const;                     // raw bytes; a character may be split over two tokens
    int id(const std::string& token) const;                  // -1 when there is no such token

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
