// agents-on-metal MODEL.gguf generate "text" [tokens]      continue a text
// agents-on-metal MODEL.gguf agents SHARED.txt QUESTIONS.txt [TOKENS] [KV_BITS] [noshare]
//                                                        one agent per line, all of them with the same shared text;
//                                                        KV_BITS is 16, 8, 4 or keys:values such as 8:4
// agents-on-metal MODEL.gguf kvcheck SHARED.txt QUESTIONS.txt [TOKENS]
//                                                        how much an 8 or 4-bit attention memory changes the predictions
// agents-on-metal MODEL.gguf tokens < text                 print the token ids of stdin
// agents-on-metal MODEL.gguf bench [LENGTH] [KV_BITS]                         speed for 1 to 16 agents, prompt speed, memory
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>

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
    o.key_bits = o.value_bits = bits;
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

// "8" or "8:4" (keys:values)
static std::pair<int, int> sizes(const std::string& s) {
    size_t at = s.find(':');
    int k = std::stoi(s);
    return {k, at == std::string::npos ? k : std::stoi(s.substr(at + 1))};
}

static std::string slurp(const char* path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(std::string("cannot read ") + path);
    return {std::istreambuf_iterator<char>(f), {}};
}

// Every question goes to its own agent. All agents have read the same text, which is stored and computed once.
static void agents(const Gguf& f, const std::string& shared, const std::string& questions, int limit, std::pair<int, int> bits, bool share) {
    Tokenizer t(f);
    Options o;
    o.key_bits = bits.first;
    o.value_bits = bits.second;
    o.max_tokens = share ? 8192 : 40960;
    Engine e(f, o);
    auto head = t.encode("<|im_start|>system\n" + shared + "<|im_end|>\n");
    std::vector<std::string> lines, answers;
    std::istringstream in(questions);
    for (std::string l; std::getline(in, l);) if (!l.empty()) lines.push_back(l);
    double t0 = now();
    int base = e.new_agent();
    if (share) e.run(prompt(base, head));
    std::vector<int> id, last;
    std::vector<Step> steps;
    for (auto& l : lines) {
        id.push_back(share ? e.fork(base) : e.new_agent());
        if (!share) for (int x : head) steps.push_back({id.back(), x, false});
        for (int x : t.encode("<|im_start|>user\n" + l + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")) steps.push_back({id.back(), x, false});
        steps.back().logits = true;
    }
    for (auto& y : e.run(steps)) last.push_back(best(y));
    double t1 = now();
    answers.resize(lines.size());
    std::vector<bool> done(lines.size());
    int made = 0, stop = t.id("<|im_end|>");
    for (int n = 0; n < limit; n++) {
        steps.clear();
        std::vector<int> who;
        for (size_t i = 0; i < lines.size(); i++) {
            if (done[i] || last[i] == stop) { done[i] = true; continue; }
            answers[i] += t.decode(last[i]);
            steps.push_back({id[i], last[i], true});
            who.push_back(int(i));
        }
        if (steps.empty()) break;
        auto y = e.run(steps);
        for (size_t k = 0; k < who.size(); k++) last[who[k]] = best(y[k]);
        made += int(who.size());
    }
    double t2 = now();
    for (size_t i = 0; i < lines.size(); i++) printf("%zu. %s\n%s\n\n", i + 1, lines[i].c_str(), answers[i].c_str());
    fprintf(stderr, "[%zu agents, %zu shared tokens, keys %d bit, values %d bit, %s] first words after %.1f s, then %.1f tokens/s together, %.1f s in all, %.0f MB attention memory\n", lines.size(), head.size(), bits.first, bits.second,
            share ? "shared" : "not shared", t1 - t0, made / (t2 - t1), t2 - t0, e.pages_in_use() * 32.0 * e.bytes_per_token() / 1e6);
}

// How much does a smaller attention memory change the predictions? The 16-bit engine writes an answer to every question;
// the others read the same text and the same answers, and their predictions are compared word piece by word piece.
static void kvcheck(const Gguf& f, const std::string& shared, const std::string& questions, int limit) {
    Tokenizer t(f);
    auto head = t.encode("<|im_start|>system\n" + shared + "<|im_end|>\n");
    Options o;
    o.max_tokens = int(head.size()) + 1024;
    std::vector<std::unique_ptr<Engine>> e;
    std::vector<int> base;
    const std::vector<std::pair<int, int>> kinds = {{16, 16}, {8, 8}, {4, 8}, {8, 4}, {4, 4}};
    for (auto [key, value] : kinds) {
        o.key_bits = key;
        o.value_bits = value;
        e.push_back(std::make_unique<Engine>(f, o));
        base.push_back(e.back()->new_agent());
        e.back()->run(prompt(base.back(), head));
    }
    size_t total = 0, same[5] = {};
    double kl[5] = {};
    std::istringstream in(questions);
    for (std::string l; std::getline(in, l);) {
        if (l.empty()) continue;
        auto q = t.encode("<|im_start|>user\n" + l + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        int a = e[0]->fork(base[0]), stop = t.id("<|im_end|>");
        std::vector<int> answer{best(e[0]->run(prompt(a, q))[0])};
        while (int(answer.size()) < limit && answer.back() != stop) answer.push_back(best(e[0]->run({{a, answer.back(), true}})[0]));
        e[0]->close(a);
        std::vector<std::vector<float>> want;
        for (int k = 0; k < 5; k++) {
            int id = e[k]->fork(base[k]);
            std::vector<Step> steps;
            for (int x : q) steps.push_back({id, x, false});
            steps.back().logits = true;
            for (size_t i = 0; i + 1 < answer.size(); i++) steps.push_back({id, answer[i], true});
            auto y = e[k]->run(steps);
            e[k]->close(id);
            if (k == 0) want = y;
            for (size_t i = 0; i < y.size(); i++) {
                same[k] += best(y[i]) == best(want[i]);
                double za = 0, zb = 0, d = 0, ta = want[i][best(want[i])], tb = y[i][best(y[i])];
                for (size_t j = 0; j < y[i].size(); j++) za += std::exp(want[i][j] - ta), zb += std::exp(y[i][j] - tb);
                for (size_t j = 0; j < y[i].size(); j++) {
                    double pa = std::exp(want[i][j] - ta) / za;
                    if (pa > 0) d += pa * ((want[i][j] - ta - std::log(za)) - (y[i][j] - tb - std::log(zb)));
                }
                kl[k] += d;
            }
        }
        total += want.size();
    }
    for (int k = 0; k < 5; k++)
        printf("keys %2d bit, values %2d bit: %6.1f KB per token, same next word piece %zu of %zu (%.1f%%), mean KL divergence %.5f\n", kinds[k].first, kinds[k].second, e[k]->bytes_per_token() / 1024.0, same[k], total, 100.0 * same[k] / total, kl[k] / total);
}

int main(int argc, char** argv) try {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 3) {
        fprintf(stderr, "usage: agents-on-metal MODEL.gguf generate TEXT [TOKENS] | agents SHARED QUESTIONS [TOKENS] [KV_BITS] [noshare] | tokens | bench\n");
        return 2;
    }
    Gguf f(argv[1]);
    std::string what = argv[2];
    if (what == "bench") {
        int length = argc > 3 ? atoi(argv[3]) : 2048;
        for (int bits : {16, 8, 4}) if (argc < 5 || atoi(argv[4]) == bits) bench(f, bits, length);
        return 0;
    }
    if (what == "agents" && argc > 4) {
        agents(f, slurp(argv[3]), slurp(argv[4]), argc > 5 ? atoi(argv[5]) : 150, argc > 6 ? sizes(argv[6]) : std::pair{16, 16}, argc < 8 || std::string(argv[7]) != "noshare");
        return 0;
    }
    if (what == "kvcheck" && argc > 4) {
        kvcheck(f, slurp(argv[3]), slurp(argv[4]), argc > 5 ? atoi(argv[5]) : 64);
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
