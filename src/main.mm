// agents-on-metal MODEL.gguf generate "text" [tokens]      continue a text
// agents-on-metal MODEL.gguf tokens < text                 print the token ids of stdin
// agents-on-metal MODEL.gguf bench [LENGTH] [KV_BITS]                         speed for 1 to 16 agents, prompt speed, memory
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <iterator>

#include "engine.hpp"
#include "tokenizer.hpp"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int best(const std::vector<float>& v) { return int(std::max_element(v.begin(), v.end()) - v.begin()); }

static std::vector<Step> prompt(int agent, const std::vector<int>& t) {
    std::vector<Step> s;
    for (int x : t) s.push_back({agent, x, false});
    s.back().logits = true;
    return s;
}

static void bench(const Gguf& f, int bits, int length) {
    Options o;
    o.kv_bits = bits;
    o.max_tokens = 12288;
    Engine e(f, o);
    std::vector<int> text;
    for (int i = 0; i < length; i++) text.push_back(1000 + (i * 7919) % 50000);
    e.run(prompt(e.new_agent(), {text.begin(), text.begin() + 64}));  // first use of the file and the pipelines
    int base = e.new_agent();
    double t = now();
    int token = best(e.run(prompt(base, text))[0]);
    t = now() - t;
    printf("kv %2d bit | prompt of %zu tokens: %.0f tokens/s | attention memory %.1f KB per token\n", bits, text.size(), text.size() / t, e.bytes_per_token() / 1024.0);
    for (int count : {1, 2, 4, 8, 16}) {
        std::vector<int> agents, last(count, token);
        for (int i = 0; i < count; i++) agents.push_back(e.fork(base));
        const int rounds = 24;
        double start = 0;
        for (int r = 0; r < rounds + 2; r++) {
            if (r == 2) start = now();
            std::vector<Step> s;
            for (int i = 0; i < count; i++) s.push_back({agents[i], last[i], true});
            auto y = e.run(s);
            for (int i = 0; i < count; i++) last[i] = best(y[i]);
        }
        double each = rounds / (now() - start);
        printf("          | %2d agents after a shared %zu-token text: %5.1f tokens/s each, %6.1f together, %zu pages\n", count, text.size(), each, each * count, e.pages_in_use());
        for (int a : agents) e.close(a);
    }
}

int main(int argc, char** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 3) {
        fprintf(stderr, "usage: agents-on-metal MODEL.gguf generate TEXT [TOKENS] | tokens | bench\n");
        return 2;
    }
    Gguf f(argv[1]);
    std::string what = argv[2];
    if (what == "bench") {
        int length = argc > 3 ? atoi(argv[3]) : 2048;
        for (int bits : {16, 8, 4}) if (argc < 5 || atoi(argv[4]) == bits) bench(f, bits, length);
        return 0;
    }
    Tokenizer t(f);
    if (what == "tokens") {
        std::string in((std::istreambuf_iterator<char>(std::cin)), {});
        for (int x : t.encode(in)) printf("%d ", x);
        printf("\n");
        return 0;
    }
    if (what == "generate" && argc > 3) {
        Engine e(f, {});
        int a = e.new_agent(), stop = t.id("<|im_end|>"), stop2 = t.id("<|endoftext|>");
        auto ids = t.encode(argv[3]);
        double t0 = now();
        int x = best(e.run(prompt(a, ids))[0]);
        double t1 = now();
        int n = 0;
        for (int limit = argc > 4 ? atoi(argv[4]) : 100; n < limit && x != stop && x != stop2; n++) {
            std::string s = t.decode(x);
            fwrite(s.data(), 1, s.size(), stdout);
            fflush(stdout);
            x = best(e.run({{a, x, true}})[0]);
        }
        fprintf(stderr, "\n[%zu prompt tokens in %.2f s, then %.1f tokens/s]\n", ids.size(), t1 - t0, n / (now() - t1));
        return 0;
    }
    return 2;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
