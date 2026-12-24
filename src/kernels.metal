// GPU kernels. Compiled when the program starts, so the Metal toolchain is not needed.
#include <metal_stdlib>
using namespace metal;

constant uint KEY [[function_constant(0)]];    // bits per number in the attention memory: 16, 8 or 4
constant uint VALUE [[function_constant(1)]];  // (kv_write is built once for the keys and once for the values)

struct Q4K { half d, dmin; uchar s[12]; uchar q[128]; };  // 256 weights in 144 bytes
struct Q6K { uchar lo[128]; uchar hi[64]; char s[16]; half d; };  // 256 weights in 210 bytes

// multiplier and minimum of the k-th run of 32 weights
inline float2 q4_scale(device const Q4K& b, uint k) {
    return k < 4 ? float2(b.s[k] & 63, b.s[k + 4] & 63)
                 : float2((b.s[k + 4] & 15) | (b.s[k - 4] >> 6) << 4, (b.s[k + 4] >> 4) | (b.s[k] >> 6) << 4);
}
// all eight at once
inline void q4_scales(device const Q4K& b, uint k, thread float4& r) {  // (scale, min) of runs 2k and 2k+1
    const uint3 u = uint3(((device const packed_uint3*)b.s)[0]);
    const uint sh = 16 * (k & 1);
    uint s, m;
    if (k < 2) { s = (u.x & 0x3f3f3f3fu) >> sh; m = (u.y & 0x3f3f3f3fu) >> sh; }
    else { s = ((u.z & 0x0f0f0f0fu) | ((u.x >> 2) & 0x30303030u)) >> sh; m = (((u.z >> 4) & 0x0f0f0f0fu) | ((u.y >> 2) & 0x30303030u)) >> sh; }
    r = float4(s & 255, m & 255, (s >> 8) & 255, (m >> 8) & 255);
}

struct MulArgs { uint cols, rows, batch; };

// ---- matrix times one vector: used when a token is generated ----------------------------------------------------
// A SIMD group of 32 lanes works on 4 rows at once. Of every 256 weights each lane takes 8.

kernel void mv_q4k(constant MulArgs& a [[buffer(0)]], device const Q4K* w [[buffer(1)]], device const float* x [[buffer(2)]],
                   device float* y [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint blocks = a.cols / 256, row = g.x * 4, k = lane / 8, i = (lane & 7) * 4;
    device const float* v = x + ulong(g.y) * a.cols;
    device const Q4K* m = w + ulong(row) * blocks;
    float4 sum = 0;
    for (uint b = 0; b < blocks; b++, v += 256) {
        const float4 x0 = *(device const float4*)(v + 64 * k + i), x1 = *(device const float4*)(v + 64 * k + 32 + i);
        const float s0 = dot(x0, float4(1)), s1 = dot(x1, float4(1));
        for (uint r = 0; r < 4; r++) {
            device const Q4K& q = m[r * blocks + b];
            const uchar4 n = *(device const uchar4*)(q.q + 32 * k + i);
            float4 z;
            q4_scales(q, k, z);
            sum[r] += float(q.d) * (z.x * dot(float4(n & 15), x0) + z.z * dot(float4(n >> 4), x1)) - float(q.dmin) * (z.y * s0 + z.w * s1);
        }
    }
    sum = simd_sum(sum);
    if (lane < 4) y[ulong(g.y) * a.rows + row + lane] = sum[lane];
}

kernel void mv_q6k(constant MulArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]],
                   device float* y [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint blocks = a.cols / 256, row = g.x * 4, j = lane / 16, odd = (lane / 8) & 1, i = (lane & 7) * 4;
    const ulong row_bytes = blocks * 210;
    device const float* v = x + ulong(g.y) * a.cols;
    float4 sum = 0;
    for (uint b = 0; b < blocks; b++, v += 256) {
        const float4 x0 = *(device const float4*)(v + 128 * j + 32 * odd + i), x1 = *(device const float4*)(v + 128 * j + 64 + 32 * odd + i);
        for (uint r = 0; r < 4; r++) {
            device const Q6K& q = *(device const Q6K*)(w + (row + r) * row_bytes + b * 210);
            const uchar4 lo = uchar4(*(device const packed_uchar4*)(q.lo + 64 * j + 32 * odd + i)), hi = uchar4(*(device const packed_uchar4*)(q.hi + 32 * j + i));
            const uint s = 8 * j + 2 * odd + i / 16;
            sum[r] += float(q.d) * (q.s[s] * dot(float4((lo & 15) | ((hi >> (2 * odd)) & 3) << 4) - 32, x0)
                                  + q.s[s + 4] * dot(float4((lo >> 4) | ((hi >> (4 + 2 * odd)) & 3) << 4) - 32, x1));
        }
    }
    sum = simd_sum(sum);
    if (lane < 4) y[ulong(g.y) * a.rows + row + lane] = sum[lane];
}

// ---- matrix times many vectors: used for prompts and for several agents at once ---------------------------------
// A threadgroup of 4 SIMD groups computes a tile of 64 rows by 32 vectors. It decodes 64 x 32 weights at a time into
// fast threadgroup memory once and uses them for all 32 vectors.

template <typename Block> void run16(device const uchar* p, uint k, uint half_, thread float4x4& o);

template <> void run16<Q4K>(device const uchar* p, uint k, uint half_, thread float4x4& o) {
    device const Q4K& b = *(device const Q4K*)p;
    const float2 s = q4_scale(b, k) * float2(b.d, b.dmin);
    device const uchar4* q = (device const uchar4*)(b.q + 32 * (k / 2) + 16 * half_);
    const uchar shift = 4 * (k & 1);
    for (uint i = 0; i < 4; i++) o[i] = float4((q[i] >> shift) & 15) * s.x - s.y;
}

template <> void run16<Q6K>(device const uchar* p, uint k, uint half_, thread float4x4& o) {
    device const Q6K& b = *(device const Q6K*)p;
    const uint j = k / 4, g = k % 4;
    const float s = float(b.d) * b.s[2 * k + half_];
    device const packed_uchar4* lo = (device const packed_uchar4*)(b.lo + 64 * j + 32 * (g & 1) + 16 * half_);
    device const packed_uchar4* hi = (device const packed_uchar4*)(b.hi + 32 * j + 16 * half_);
    const uchar a = 4 * (g >> 1), c = 2 * g;
    for (uint i = 0; i < 4; i++) o[i] = (float4(((uchar4(lo[i]) >> a) & 15) | ((uchar4(hi[i]) >> c) & 3) << 4) - 32) * s;
}

struct Half { half w[256]; };  // some files keep a few matrices in 16 bits

template <> void run16<Half>(device const uchar* p, uint k, uint half_, thread float4x4& o) {
    device const half4* w = (device const half4*)(p + (32 * k + 16 * half_) * 2);
    for (uint i = 0; i < 4; i++) o[i] = float4(w[i]);
}

template <typename Block>
kernel void mm(constant MulArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
               threadgroup float* A [[threadgroup(0)]], threadgroup float* B [[threadgroup(1)]], threadgroup float* C [[threadgroup(2)]],
               uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint r0 = g.x * 64, b0 = g.y * 32, half_ = t & 1, r = t >> 1;  // 128 threads: 64 rows, two halves of a run of 32
    const ulong row_bytes = a.cols / 256 * sizeof(Block);
    device const uchar* row = w + (r0 + r) * row_bytes;
    const uint n = min(32u, a.batch - b0);
    const bool few = n <= 8;  // then the 4 groups split the weights instead of the vectors, and their parts are added up
    simdgroup_float8x8 out[8];
    for (uint i = 0; i < 8; i++) out[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint c = 0; c < a.cols; c += 32) {
        float4x4 v;
        run16<Block>(row + c / 256 * sizeof(Block), (c & 255) / 32, half_, v);
        threadgroup float4* to = (threadgroup float4*)(A + r * 32 + half_ * 16);
        for (uint i = 0; i < 4; i++) to[i] = v[i];
        for (uint i = 0; i < 2; i++) {  // 128 threads x 2 x 4 values = 32 vectors of 32
            const uint at = t * 8 + i * 4, vec = at / 32;
            *(threadgroup float4*)(B + at) = vec < n ? *(device const float4*)(x + ulong(b0 + vec) * a.cols + c + at % 32) : float4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = few ? sg : 0; k < (few ? sg + 1 : 4); k++) {
            simdgroup_float8x8 mb, ma;
            simdgroup_load(mb, B + (few ? 0 : sg * 8 * 32) + k * 8, 32);
            for (uint i = 0; i < 8; i++) {
                simdgroup_load(ma, A + i * 8 * 32 + k * 8, 32, ulong2(0), true);
                simdgroup_multiply_accumulate(out[i], mb, ma, out[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 8; i++) simdgroup_store(out[i], C + sg * 8 * 64 + i * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4; i++) {  // 128 threads x 4 x 4 values = 32 vectors of 64
        const uint at = t * 16 + i * 4, vec = at / 64;
        if (few && vec < n) *(device float4*)(y + ulong(b0 + vec) * a.rows + r0 + at % 64) =
            ((threadgroup float4*)(C + at))[0] + ((threadgroup float4*)(C + at + 512))[0] + ((threadgroup float4*)(C + at + 1024))[0] + ((threadgroup float4*)(C + at + 1536))[0];
        else if (vec < n) *(device float4*)(y + ulong(b0 + vec) * a.rows + r0 + at % 64) = *(threadgroup float4*)(C + at);
    }
}
template [[host_name("mm_q4k")]] kernel void mm<Q4K>(constant MulArgs&, device const uchar*, device const float*, device float*, threadgroup float*, threadgroup float*, threadgroup float*, uint3, uint, uint);
template [[host_name("mm_f16")]] kernel void mm<Half>(constant MulArgs&, device const uchar*, device const float*, device float*, threadgroup float*, threadgroup float*, threadgroup float*, uint3, uint, uint);
template [[host_name("mm_q6k")]] kernel void mm<Q6K>(constant MulArgs&, device const uchar*, device const float*, device float*, threadgroup float*, threadgroup float*, threadgroup float*, uint3, uint, uint);

// ---- small steps ------------------------------------------------------------------------------------------------

struct Dims { uint dim, heads, kv_heads, head, ffn, batch; float eps, theta; };

kernel void rms_norm(constant Dims& d [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device float* y [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]], uint n [[threads_per_simdgroup]]) {
    device const float4* v = (device const float4*)(x + ulong(row) * d.dim);
    float s = 0;
    for (uint i = t; i < d.dim / 4; i += n) s += dot(v[i], v[i]);
    s = rsqrt(simd_sum(s) / d.dim + d.eps);
    for (uint i = t; i < d.dim / 4; i += n) ((device float4*)(y + ulong(row) * d.dim))[i] = v[i] * s * ((device const float4*)w)[i];
}

// normalise every head of the queries or keys, then turn it by its position (rotary embedding)
kernel void norm_rope(constant Dims& d [[buffer(0)]], device float* x [[buffer(1)]], device const float* w [[buffer(2)]], device const uint* pos [[buffer(3)]],
                      constant uint& heads [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]]) {
    device float* v = x + (ulong(g.y) * heads + g.x) * 128;
    float s = 0;
    for (uint i = t; i < 128; i += 32) s += v[i] * v[i];
    s = rsqrt(simd_sum(s) / 128 + d.eps);
    for (uint i = t; i < 64; i += 32) {
        const float a = v[i] * s * w[i], b = v[i + 64] * s * w[i + 64];
        const float angle = float(pos[g.y]) * pow(d.theta, -float(i) / 64);
        const float c = cos(angle), n = sin(angle);
        v[i] = a * c - b * n;
        v[i + 64] = a * n + b * c;
    }
}

kernel void add(device float4* x [[buffer(0)]], device const float4* y [[buffer(1)]], uint i [[thread_position_in_grid]]) { x[i] += y[i]; }

kernel void silu_mul(device float4* x [[buffer(0)]], device const float4* y [[buffer(1)]], uint i [[thread_position_in_grid]]) { x[i] = x[i] / (1 + exp(-x[i])) * y[i]; }

// ---- attention memory (KV cache) --------------------------------------------------------------------------------
// One vector is 128 values. 16 bits: 256 bytes. 8 or 4 bits: a scale for every 32 values (8 bytes) and then the values.

inline ulong vec_bytes(uint bits) { return bits == 16 ? 256 : bits == 8 ? 136 : 72; }

kernel void kv_write(constant Dims& d [[buffer(0)]], device const float* x [[buffer(1)]], device uchar* mem [[buffer(2)]], device const uint* cell [[buffer(3)]],
                     uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]]) {
    device const float* v = x + (ulong(g.y) * d.kv_heads + g.x) * 128;
    device uchar* out = mem + (ulong(cell[g.y]) * d.kv_heads + g.x) * vec_bytes(KEY);
    for (uint k = 0; k < 4; k++) {
        const float f = v[32 * k + t];
        if (KEY == 16) { ((device half*)out)[32 * k + t] = half(f); continue; }
        const float top = simd_max(abs(f));
        const half scale = half(top / (KEY == 8 ? 127 : 7));
        if (t == 0) ((device half*)out)[k] = scale;
        const int q = scale > 0 ? int(clamp(rint(f / float(scale)), KEY == 8 ? -127.f : -7.f, KEY == 8 ? 127.f : 7.f)) : 0;
        if (KEY == 8) { ((device char*)(out + 8))[32 * k + t] = char(q); continue; }
        const int next = simd_shuffle_down(q, 1);  // two neighbours share a byte; the even lane writes it
        if ((t & 1) == 0) out[8 + 16 * k + t / 2] = uchar(q + 8) | uchar(next + 8) << 4;
    }
}

inline float4 kv_read(device const uchar* p, uint lane, uint bits) {
    if (bits == 16) return float4(((device const half4*)p)[lane]);
    const float s = ((device const half*)p)[lane / 8];
    if (bits == 8) return float4(((device const char4*)(p + 8))[lane]) * s;
    const uchar2 b = ((device const uchar2*)(p + 8))[lane];
    return (float4(b.x & 15, b.x >> 4, b.y & 15, b.y >> 4) - 8) * s;
}

constant uint PAGE = 32;  // tokens per page

struct Item { uint pages, count; };  // where this query's page list starts, and how many tokens it may look at

// A query reads the pages of its own agent. Agents that began with the same text list the same pages, so the shared
// part is stored once. Softmax is computed while reading; 4 SIMD groups split the pages and their parts are merged.
kernel void attention(constant Dims& d [[buffer(0)]], device const float* q [[buffer(1)]], device const uchar* keys [[buffer(2)]], device const uchar* values [[buffer(3)]],
                      device const Item* items [[buffer(4)]], device const uint* pages [[buffer(5)]], device float* out [[buffer(6)]],
                      threadgroup float4* part [[threadgroup(0)]], threadgroup float2* mass [[threadgroup(1)]],
                      uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const ulong at = (ulong(g.y) * d.heads + g.x) * 128;
    const float4 qv = ((device const float4*)(q + at))[t] * (1 / sqrt(128.f));
    const uint kv_head = g.x * d.kv_heads / d.heads;
    const ulong kb = vec_bytes(KEY), vb = vec_bytes(VALUE);
    const Item it = items[g.y];
    float4 acc = 0;
    float top = -1e30f, sum = 0;
    for (uint p = sg; p * PAGE < it.count; p += nsg) {
        const ulong first = ulong(pages[it.pages + p]) * PAGE * d.kv_heads + kv_head;
        const uint n = min(PAGE, it.count - p * PAGE);
        for (uint c = 0; c < n; c++) {
            const float s = simd_sum(dot(qv, kv_read(keys + (first + c * d.kv_heads) * kb, t, KEY)));
            const float4 v = kv_read(values + (first + c * d.kv_heads) * vb, t, VALUE);
            if (s > top) {
                const float shrink = exp(top - s);  // zero for the first token
                acc = acc * shrink + v;
                sum = sum * shrink + 1;
                top = s;
            } else {
                const float e = exp(s - top);
                acc += e * v;
                sum += e;
            }
        }
    }
    part[sg * 32 + t] = acc;
    if (t == 0) mass[sg] = float2(top, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float best = -1e30f, total = 0;
    for (uint i = 0; i < nsg; i++) best = max(best, mass[i].x);
    float4 r = 0;
    for (uint i = 0; i < nsg; i++) {
        if (mass[i].y == 0) continue;
        const float e = exp(mass[i].x - best);
        r += e * part[i * 32 + t];
        total += e * mass[i].y;
    }
    ((device float4*)(out + at))[t] = r / total;
}
