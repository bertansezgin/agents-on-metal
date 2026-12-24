// Runs a Qwen3 model on the GPU for several agents (sequences) at once.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "gguf.hpp"

struct Step {      // one token of one agent
    int agent;
    int token;
    bool logits;   // is the prediction after this token needed?
};

struct Options {
    int key_bits = 16, value_bits = 16;  // attention memory: 16, 8 or 4 bits per number
    int max_tokens = 8192;      // size of the attention memory, shared by all agents
    uint32_t simple = 1;             // up to this many tokens at once the vector kernels are used
    std::string kernels = "src/kernels.metal";
};

class Engine {
public:
    Engine(const Gguf& file, Options options);
    ~Engine();

    int new_agent();                  // an empty context
    int fork(int agent);              // a second agent that goes on from the same text; the pages are shared, not copied
    void close(int agent);            // gives its pages back
    int length(int agent) const;

    // Feeds tokens and returns one row of `vocab` logits for every step that asked for them.
    std::vector<std::vector<float>> run(const std::vector<Step>& steps);

    int vocab() const;
    size_t bytes_per_token() const;   // attention memory of one token
    size_t pages_in_use() const;
    double gpu_seconds() const;       // time spent on the GPU so far

private:
    struct Impl;
    std::unique_ptr<Impl> m;
};
