// Compares the GPU engine with the plain C++ reference on the real model. Usage, from the project folder: check MODEL.gguf
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>

#include "../src/engine.hpp"
#include "../src/reference.hpp"
#include "../src/tokenizer.hpp"

static std::string slurp(const char* p) { std::ifstream f(p); return {std::istreambuf_iterator<char>(f), {}}; }
static int failures = 0;
static void expect(bool ok, const char* what, double value) {
    printf("%s %-68s %.5f\n", ok ? "ok  " : "FAIL", what, value);
    failures += !ok;
}
static int best(const std::vector<float>& v) { return int(std::max_element(v.begin(), v.end()) - v.begin()); }
static double worst(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
    double w = 0;
    for (size_t i = 0; i < a.size(); i++) for (size_t j = 0; j < a[i].size(); j++) w = std::max(w, std::abs(double(a[i][j]) - b[i][j]));
    return w;
}
static std::vector<Step> all(int agent, const std::vector<int>& t) {
    std::vector<Step> s;
    for (int x : t) s.push_back({agent, x, true});
    return s;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    Gguf f(argv[1]);
    // 203 tokens: several pages of 32, so that all four SIMD groups of the attention kernel have work to merge
    Tokenizer words(f);
    auto text = words.encode(slurp("examples/shared.txt"));
    text.resize(203);
    auto ref = reference::logits(f, text);
    Options o;
    o.max_tokens = 2048;
    Engine e(f, o);
    int a = e.new_agent();
    auto whole = e.run(all(a, text));  // all tokens at once: the matrix kernels
    expect(worst(ref, whole) < 0.05, "prompt in one batch: largest logit difference to the reference", worst(ref, whole));
    int same = 0;
    for (size_t i = 0; i < text.size(); i++) same += best(ref[i]) == best(whole[i]);
    expect(same >= int(text.size()) - 1, "positions with the same most likely token, of 203", same);
    int b = e.new_agent();
    std::vector<std::vector<float>> single;
    for (int t : text) single.push_back(e.run({{b, t, true}})[0]);  // one by one: the vector kernels
    expect(worst(ref, single) < 0.05, "one token at a time: largest logit difference to the reference", worst(ref, single));

    // forks share pages and must not disturb each other
    size_t before = e.pages_in_use();
    int c = e.fork(a), d = e.fork(a);
    expect(e.pages_in_use() == before, "a fork takes no memory", double(e.pages_in_use() - before));
    auto two = e.run({{c, 100, true}, {d, 200, true}});
    int alone = e.new_agent();
    auto t2 = text;
    t2.push_back(200);
    auto want = e.run(all(alone, t2)).back();
    expect(worst({two[1]}, {want}) < 0.05, "a forked agent answers like one that read everything itself", worst({two[1]}, {want}));
    auto again = e.run({{a, 200, true}});
    expect(worst(again, {want}) < 0.05, "the original agent is not changed by its forks", worst(again, {want}));
    e.close(c); e.close(d); e.close(b); e.close(alone); e.close(a);
    expect(e.pages_in_use() == 0, "closing agents gives every page back", double(e.pages_in_use()));

    for (int bits : {8, 4}) {
        Options q = o;
        q.key_bits = q.value_bits = bits;
        Engine s(f, q);
        auto r = s.run(all(s.new_agent(), text));
        int agree = 0;
        for (size_t i = 0; i < text.size(); i++) agree += best(ref[i]) == best(r[i]);
        expect(agree >= int(text.size()) * (bits == 4 ? 70 : 95) / 100, bits == 8 ? "8-bit attention memory: same most likely token, of 203" : "4-bit attention memory: same most likely token, of 203", agree);
    }
    return failures != 0;
}
