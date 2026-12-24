// Plain C++ decoding of the two weight formats: used for token embeddings and as the reference the GPU code is tested against.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#include "gguf.hpp"

inline float half_to_float(const uint8_t* p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return h;
}

// 256 weights in 144 bytes: scale and minimum (half floats), 8+8 six-bit multipliers in 12 bytes, 128 bytes of 4-bit values.
inline void decode_q4k(const uint8_t* b, float* y) {
    float d = half_to_float(b), dmin = half_to_float(b + 2);
    const uint8_t *s = b + 4, *q = b + 16;
    for (int k = 0; k < 8; k++) {
        int ls = k < 4 ? s[k] & 63 : (s[k + 4] & 15) | (s[k - 4] >> 6) << 4;
        int lm = k < 4 ? s[k + 4] & 63 : (s[k + 4] >> 4) | (s[k] >> 6) << 4;
        for (int i = 0; i < 32; i++) y[32 * k + i] = d * ls * ((q[32 * (k / 2) + i] >> 4 * (k & 1)) & 15) - dmin * lm;
    }
}

// 256 weights in 210 bytes: low 4 bits (128 bytes), high 2 bits (64 bytes), 16 signed multipliers, scale.
inline void decode_q6k(const uint8_t* b, float* y) {
    const uint8_t *lo = b, *hi = b + 128;
    const int8_t* s = reinterpret_cast<const int8_t*>(b + 192);
    float d = half_to_float(b + 208);
    for (int k = 0; k < 8; k++) {
        int j = k / 4, g = k % 4;
        for (int i = 0; i < 32; i++) {
            int v = ((lo[64 * j + 32 * (g & 1) + i] >> 4 * (g >> 1)) & 15) | ((hi[32 * j + i] >> 2 * g) & 3) << 4;
            y[32 * k + i] = d * s[2 * k + i / 16] * (v - 32);
        }
    }
}

inline void decode_row(const Gguf& f, const Tensor& t, uint64_t row, float* y) {
    const uint8_t* p = f.data + t.offset + row * t.row_bytes();
    if (t.type == F32) { memcpy(y, p, t.cols * 4); return; }
    if (t.type == F16) { for (uint64_t c = 0; c < t.cols; c++) y[c] = half_to_float(p + 2 * c); return; }
    size_t step = t.type == Q4_K ? 144 : 210;
    for (uint64_t c = 0; c < t.cols; c += 256, p += step) t.type == Q4_K ? decode_q4k(p, y + c) : decode_q6k(p, y + c);
}
