// The same model in plain C++, without the GPU and without shortcuts. Slow on purpose: the GPU code is compared with it.
#pragma once
#include <cmath>
#include <string>
#include <thread>
#include <vector>

#include "quant.hpp"

namespace reference {
using Mat = std::vector<std::vector<float>>;

inline float dot(const float* a, const float* b, size_t n) {
#pragma clang fp reassociate(on)
    float s = 0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

inline Mat mul(const Gguf& f, const Tensor& t, const Mat& x) {
    Mat y(x.size(), std::vector<float>(t.rows));
    std::vector<std::thread> pool;
    const size_t parts = std::max(1u, std::thread::hardware_concurrency());
    for (size_t p = 0; p < parts; p++)
        pool.emplace_back([&, p] {
            std::vector<float> w(t.cols);
            for (size_t r = t.rows * p / parts; r < t.rows * (p + 1) / parts; r++) {
                decode_row(f, t, r, w.data());
                for (size_t b = 0; b < x.size(); b++) y[b][r] = dot(w.data(), x[b].data(), t.cols);
            }
        });
    for (auto& t_ : pool) t_.join();
    return y;
}

inline void rms(const Gguf& f, const Tensor& w, float* x, size_t n, float eps) {
    std::vector<float> g(n);
    decode_row(f, w, 0, g.data());
    float s = 1 / std::sqrt(dot(x, x, n) / n + eps);
    for (size_t i = 0; i < n; i++) x[i] *= s * g[i];
}

// logits after every token
inline Mat logits(const Gguf& f, const std::vector<int>& tokens, int max_layers = 1 << 30) {
    auto num = [&](const char* k) { return f.number(std::string("qwen3.") + k); };
    const int dim = int(num("embedding_length")), heads = int(num("attention.head_count")), kvh = int(num("attention.head_count_kv")), n = int(tokens.size());
    const float eps = float(num("attention.layer_norm_rms_epsilon"));
    const double theta = num("rope.freq_base");
    const Tensor& embd = f.tensor("token_embd.weight");
    Mat h(n, std::vector<float>(dim));
    for (int i = 0; i < n; i++) decode_row(f, embd, tokens[i], h[i].data());
    for (int l = 0; l < std::min(int(num("block_count")), max_layers); l++) {
        auto t = [&](const char* name) { return f.tensor("blk." + std::to_string(l) + "." + name + ".weight"); };
        Mat x = h;
        for (auto& r : x) rms(f, t("attn_norm"), r.data(), dim, eps);
        Mat q = mul(f, t("attn_q"), x), k = mul(f, t("attn_k"), x), v = mul(f, t("attn_v"), x), a(n, std::vector<float>(heads * 128));
        for (int i = 0; i < n; i++)
            for (auto [m, count, w] : {std::tuple{&q, heads, t("attn_q_norm")}, std::tuple{&k, kvh, t("attn_k_norm")}})
                for (int c = 0; c < count; c++) {
                    float* p = (*m)[i].data() + 128 * c;
                    rms(f, w, p, 128, eps);
                    for (int j = 0; j < 64; j++) {
                        double angle = i * std::pow(theta, -j / 64.0);
                        float s = float(std::sin(angle)), co = float(std::cos(angle)), p0 = p[j], p1 = p[j + 64];
                        p[j] = p0 * co - p1 * s;
                        p[j + 64] = p0 * s + p1 * co;
                    }
                }
        for (int i = 0; i < n; i++)
            for (int c = 0; c < heads; c++) {
                std::vector<double> e(i + 1);
                double top = -1e30, sum = 0;
                const int g = c * kvh / heads;
                for (int j = 0; j <= i; j++) top = std::max(top, e[j] = dot(q[i].data() + 128 * c, k[j].data() + 128 * g, 128) / std::sqrt(128.0));
                for (double& s : e) sum += s = std::exp(s - top);
                for (int j = 0; j <= i; j++)
                    for (int z = 0; z < 128; z++) a[i][128 * c + z] += float(e[j] / sum) * v[j][128 * g + z];
            }
        Mat o = mul(f, t("attn_output"), a);
        for (int i = 0; i < n; i++) for (int j = 0; j < dim; j++) h[i][j] += o[i][j];
        x = h;
        for (auto& r : x) rms(f, t("ffn_norm"), r.data(), dim, eps);
        Mat gate = mul(f, t("ffn_gate"), x), up = mul(f, t("ffn_up"), x);
        for (int i = 0; i < n; i++) for (size_t j = 0; j < gate[i].size(); j++) gate[i][j] = gate[i][j] / (1 + std::exp(-gate[i][j])) * up[i][j];
        o = mul(f, t("ffn_down"), gate);
        for (int i = 0; i < n; i++) for (int j = 0; j < dim; j++) h[i][j] += o[i][j];
    }
    for (auto& r : h) rms(f, f.tensor("output_norm.weight"), r.data(), dim, eps);
    return mul(f, f.tensors.count("output.weight") ? f.tensor("output.weight") : embd, h);
}
}  // namespace reference
