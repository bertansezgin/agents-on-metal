#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.hpp"

#include <algorithm>
#include <stdexcept>

#include "quant.hpp"

namespace {
constexpr int PAGE = 32;    // tokens per page, the same number as in kernels.metal
constexpr int BATCH = 256;  // tokens per GPU command
struct Dims { uint32_t dim, heads, kv_heads, head, ffn, batch; float eps, theta; };
struct MulArgs { uint32_t cols, rows, batch; };
struct Item { uint32_t pages, count; };
struct Layer { Tensor norm, q, k, v, o, q_norm, k_norm, ffn_norm, gate, up, down; };
struct Agent { std::vector<int> pages; int length = 0; bool open = true; };
}  // namespace

struct Engine::Impl {
    const Gguf& file;
    Options opt;
    Dims d{};
    int vocab = 0;
    std::vector<Layer> layers;
    Tensor embd, out_norm, out;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> weights, h, n, q, k, v, a, up, gate, down, logits, pos, cell, items, pages_buf;
    std::vector<id<MTLBuffer>> keys, values;  // one pair per layer
    id<MTLComputePipelineState> mv4, mv6, mm4, mm6, mm16, rms, rope, add, silu, write_key, write_value, attn;
    std::vector<Agent> agents;
    std::vector<int> refs, free_pages;
    size_t key_bytes = 0, value_bytes = 0;  // of one vector of 128 numbers
    double gpu = 0;

    Impl(const Gguf& f, Options o) : file(f), opt(std::move(o)) {
        if (f.strings.at("general.architecture") != "qwen3") throw std::runtime_error("only Qwen3 models are supported");
        for (int b : {opt.key_bits, opt.value_bits}) if (b != 16 && b != 8 && b != 4) throw std::runtime_error("the attention memory takes 16, 8 or 4 bits");
        auto num = [&](const char* key) { return f.number(std::string("qwen3.") + key); };
        d = {uint32_t(num("embedding_length")), uint32_t(num("attention.head_count")), uint32_t(num("attention.head_count_kv")), uint32_t(num("attention.key_length")),
             uint32_t(num("feed_forward_length")), 0, float(num("attention.layer_norm_rms_epsilon")), float(num("rope.freq_base"))};
        if (d.head != 128) throw std::runtime_error("only heads of 128 values are supported");
        embd = f.tensor("token_embd.weight");
        out_norm = f.tensor("output_norm.weight");
        out = f.tensors.count("output.weight") ? f.tensor("output.weight") : embd;  // small models reuse the embedding
        vocab = int(embd.rows);
        for (int i = 0; i < int(num("block_count")); i++) {
            auto t = [&](const char* name) { return f.tensor("blk." + std::to_string(i) + "." + name + ".weight"); };
            layers.push_back({t("attn_norm"), t("attn_q"), t("attn_k"), t("attn_v"), t("attn_output"), t("attn_q_norm"), t("attn_k_norm"), t("ffn_norm"), t("ffn_gate"), t("ffn_up"), t("ffn_down")});
        }
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("no Metal device");
        queue = [dev newCommandQueue];
        weights = [dev newBufferWithBytesNoCopy:f.data length:f.mapped options:MTLResourceStorageModeShared deallocator:nil];
        if (!weights) throw std::runtime_error("the GPU cannot map the model file");
        compile();
        auto floats = [&](size_t count) { return buffer(count * 4); };
        h = floats(BATCH * d.dim); n = floats(BATCH * d.dim); a = floats(BATCH * d.heads * 128); q = floats(BATCH * d.heads * 128);
        k = floats(BATCH * d.kv_heads * 128); v = floats(BATCH * d.kv_heads * 128); gate = floats(BATCH * d.ffn); up = floats(BATCH * d.ffn); down = floats(BATCH * d.dim);
        logits = floats(size_t(32) * vocab);
        pos = buffer(BATCH * 4); cell = buffer(BATCH * 4); items = buffer(BATCH * sizeof(Item));
        int count = (opt.max_tokens + PAGE - 1) / PAGE;
        pages_buf = buffer(size_t(BATCH) * count * 4);
        auto bytes = [](int bits) { return bits == 16 ? 256 : bits == 8 ? 136 : 72; };
        key_bytes = bytes(opt.key_bits);
        value_bytes = bytes(opt.value_bits);
        for (size_t i = 0; i < layers.size(); i++) {
            keys.push_back(buffer(size_t(count) * PAGE * d.kv_heads * key_bytes));
            values.push_back(buffer(size_t(count) * PAGE * d.kv_heads * value_bytes));
        }
        refs.assign(count, 0);
        for (int i = count - 1; i >= 0; i--) free_pages.push_back(i);
    }

    id<MTLBuffer> buffer(size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("not enough GPU memory");
        return b;
    }

    void compile() {
        NSError* e = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(opt.kernels.c_str()) encoding:NSUTF8StringEncoding error:&e];
        if (!src) throw std::runtime_error("cannot read " + opt.kernels);
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&e];
        if (!lib) throw std::runtime_error(e.localizedDescription.UTF8String);
        auto make = [&](NSString* name, uint32_t key = 16, uint32_t value = 16) {
            MTLFunctionConstantValues* c = [MTLFunctionConstantValues new];
            [c setConstantValue:&key type:MTLDataTypeUInt atIndex:0];
            [c setConstantValue:&value type:MTLDataTypeUInt atIndex:1];
            NSError* err = nil;
            id<MTLFunction> f = [lib newFunctionWithName:name constantValues:c error:&err];
            id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
            if (!p) throw std::runtime_error(std::string(name.UTF8String) + ": " + (err ? err.localizedDescription.UTF8String : "not found"));
            if (p.threadExecutionWidth != 32) throw std::runtime_error("this GPU does not use SIMD groups of 32");
            return p;
        };
        mv4 = make(@"mv_q4k"); mv6 = make(@"mv_q6k"); mm4 = make(@"mm_q4k"); mm6 = make(@"mm_q6k"); mm16 = make(@"mm_f16");
        rms = make(@"rms_norm"); rope = make(@"norm_rope"); add = make(@"add"); silu = make(@"silu_mul"); attn = make(@"attention", opt.key_bits, opt.value_bits);
        write_key = make(@"kv_write", opt.key_bits); write_value = make(@"kv_write", opt.value_bits);
    }

    // ---- pages ----
    int take_page() {
        if (free_pages.empty()) throw std::runtime_error("the attention memory is full");
        int p = free_pages.back();
        free_pages.pop_back();
        refs[p] = 1;
        return p;
    }
    void drop_page(int p) {
        if (--refs[p] == 0) free_pages.push_back(p);
    }
    int next_cell(Agent& s) {
        int in_page = s.length % PAGE;
        if (in_page == 0) {
            s.pages.push_back(take_page());
        } else if (refs[s.pages.back()] > 1) {  // the last page is shared and about to change: take a copy first
            int from = s.pages.back(), to = take_page();
            for (auto [list, one] : {std::pair{&keys, key_bytes}, std::pair{&values, value_bytes}})
                for (size_t bytes = PAGE * d.kv_heads * one; id<MTLBuffer> b : *list) memcpy(static_cast<char*>(b.contents) + to * bytes, static_cast<char*>(b.contents) + from * bytes, bytes);
            drop_page(from);
            s.pages.back() = to;
        }
        s.length++;
        return s.pages.back() * PAGE + in_page;
    }

    // ---- commands ----
    static void wait(id<MTLComputeCommandEncoder> e) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
    void mul(id<MTLComputeCommandEncoder> e, const Tensor& t, id<MTLBuffer> x, size_t x_off, id<MTLBuffer> y, uint32_t batch) {
        MulArgs args{uint32_t(t.cols), uint32_t(t.rows), batch};
        bool many = batch > opt.simple || t.type == F16;  // for very few vectors the simple kernel is faster
        bool q4 = t.type == Q4_K;
        [e setComputePipelineState:t.type == F16 ? mm16 : many ? (q4 ? mm4 : mm6) : (q4 ? mv4 : mv6)];
        [e setBytes:&args length:sizeof args atIndex:0];
        [e setBuffer:weights offset:t.offset atIndex:1];
        [e setBuffer:x offset:x_off atIndex:2];
        [e setBuffer:y offset:0 atIndex:3];
        if (many) {
            [e setThreadgroupMemoryLength:64 * 32 * 4 atIndex:0];
            [e setThreadgroupMemoryLength:32 * 32 * 4 atIndex:1];
            [e setThreadgroupMemoryLength:32 * 64 * 4 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(t.rows / 64, (batch + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [e dispatchThreadgroups:MTLSizeMake(t.rows / 4, batch, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    void norm(id<MTLComputeCommandEncoder> e, const Tensor& w, id<MTLBuffer> x, id<MTLBuffer> y, size_t off, uint32_t rows) {
        [e setComputePipelineState:rms];
        [e setBytes:&d length:sizeof d atIndex:0];
        [e setBuffer:x offset:off atIndex:1];
        [e setBuffer:weights offset:w.offset atIndex:2];
        [e setBuffer:y offset:off atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void turn(id<MTLComputeCommandEncoder> e, const Tensor& w, id<MTLBuffer> x, uint32_t heads) {
        [e setComputePipelineState:rope];
        [e setBytes:&d length:sizeof d atIndex:0];
        [e setBuffer:x offset:0 atIndex:1];
        [e setBuffer:weights offset:w.offset atIndex:2];
        [e setBuffer:pos offset:0 atIndex:3];
        [e setBytes:&heads length:4 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(heads, d.batch, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void remember(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> how, id<MTLBuffer> x, id<MTLBuffer> memory) {
        [e setComputePipelineState:how];
        [e setBytes:&d length:sizeof d atIndex:0];
        [e setBuffer:x offset:0 atIndex:1];
        [e setBuffer:memory offset:0 atIndex:2];
        [e setBuffer:cell offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(d.kv_heads, d.batch, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    void pair(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, id<MTLBuffer> x, id<MTLBuffer> y, size_t floats) {
        [e setComputePipelineState:p];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:y offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(floats / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void batch(const Step* steps, int count, std::vector<std::vector<float>>& result) {
        d.batch = count;
        auto* p = static_cast<uint32_t*>(pos.contents);
        auto* c = static_cast<uint32_t*>(cell.contents);
        auto* it = static_cast<Item*>(items.contents);
        auto* list = static_cast<uint32_t*>(pages_buf.contents);
        for (int i = 0; i < count; i++) {
            Agent& s = agents.at(steps[i].agent);
            if (steps[i].token < 0 || steps[i].token >= vocab) throw std::runtime_error("token out of range");
            p[i] = s.length;
            c[i] = next_cell(s);
            decode_row(file, embd, steps[i].token, static_cast<float*>(h.contents) + size_t(i) * d.dim);
        }
        std::vector<int> start(agents.size(), -1);  // after all cells are taken, because a shared page may have been replaced
        uint32_t used = 0;
        for (int i = 0; i < count; i++) {
            int id = steps[i].agent;
            if (start[id] < 0) {
                start[id] = used;
                for (int page : agents[id].pages) list[used++] = page;
            }
            it[i] = {uint32_t(start[id]), p[i] + 1};
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (size_t l = 0; l < layers.size(); l++) {
            // steps between two waits do not depend on each other and may run at the same time
            const Layer& y = layers[l];
            norm(e, y.norm, h, n, 0, count);
            wait(e);
            mul(e, y.q, n, 0, q, count);
            mul(e, y.k, n, 0, k, count);
            mul(e, y.v, n, 0, v, count);
            wait(e);
            turn(e, y.q_norm, q, d.heads);
            turn(e, y.k_norm, k, d.kv_heads);
            remember(e, write_value, v, values[l]);
            wait(e);
            remember(e, write_key, k, keys[l]);
            wait(e);
            [e setComputePipelineState:attn];
            [e setBytes:&d length:sizeof d atIndex:0];
            [e setBuffer:q offset:0 atIndex:1];
            [e setBuffer:keys[l] offset:0 atIndex:2];
            [e setBuffer:values[l] offset:0 atIndex:3];
            [e setBuffer:items offset:0 atIndex:4];
            [e setBuffer:pages_buf offset:0 atIndex:5];
            [e setBuffer:a offset:0 atIndex:6];
            [e setThreadgroupMemoryLength:4 * 32 * 16 atIndex:0];
            [e setThreadgroupMemoryLength:64 atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(d.heads, count, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            wait(e);
            mul(e, y.o, a, 0, down, count);
            wait(e);
            pair(e, add, h, down, size_t(count) * d.dim);
            wait(e);
            norm(e, y.ffn_norm, h, n, 0, count);
            wait(e);
            mul(e, y.gate, n, 0, gate, count);
            mul(e, y.up, n, 0, up, count);
            wait(e);
            pair(e, silu, gate, up, size_t(count) * d.ffn);
            wait(e);
            mul(e, y.down, gate, 0, down, count);
            wait(e);
            pair(e, add, h, down, size_t(count) * d.dim);
            wait(e);
        }
        [e endEncoding];
        finish(cb);
        // predictions, at most 32 rows at a time; the wanted rows are moved together first
        std::vector<int> want;
        for (int i = 0; i < count; i++) if (steps[i].logits) want.push_back(i);
        float* hidden = static_cast<float*>(h.contents);
        for (size_t i = 0; i < want.size(); i++) if (int(i) != want[i]) memcpy(hidden + i * d.dim, hidden + size_t(want[i]) * d.dim, d.dim * 4);
        for (size_t from = 0; from < want.size(); from += 32) {
            uint32_t rows = uint32_t(std::min<size_t>(32, want.size() - from));
            cb = [queue commandBuffer];
            e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            norm(e, out_norm, h, n, from * d.dim * 4, rows);
            wait(e);
            mul(e, out, n, from * d.dim * 4, logits, rows);
            [e endEncoding];
            finish(cb);
            const float* y = static_cast<const float*>(logits.contents);
            for (uint32_t r = 0; r < rows; r++) result.emplace_back(y + size_t(r) * vocab, y + size_t(r + 1) * vocab);
        }
    }
    void finish(id<MTLCommandBuffer> cb) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) throw std::runtime_error(cb.error.localizedDescription.UTF8String);
        gpu += cb.GPUEndTime - cb.GPUStartTime;
    }
};

Engine::Engine(const Gguf& file, Options o) { @autoreleasepool { m = std::make_unique<Impl>(file, std::move(o)); } }
Engine::~Engine() = default;
int Engine::new_agent() { m->agents.push_back({}); return int(m->agents.size()) - 1; }
int Engine::fork(int id) {
    Agent copy = m->agents.at(id);
    for (int p : copy.pages) m->refs[p]++;
    m->agents.push_back(copy);
    return int(m->agents.size()) - 1;
}
void Engine::close(int id) {
    Agent& s = m->agents.at(id);
    for (int p : s.pages) m->drop_page(p);
    s = {{}, 0, false};
}
int Engine::length(int id) const { return m->agents.at(id).length; }
int Engine::vocab() const { return m->vocab; }
size_t Engine::bytes_per_token() const { return m->layers.size() * m->d.kv_heads * (m->key_bytes + m->value_bytes); }
size_t Engine::pages_in_use() const { return m->refs.size() - m->free_pages.size(); }
double Engine::gpu_seconds() const { return m->gpu; }
std::vector<std::vector<float>> Engine::run(const std::vector<Step>& steps) {
    std::vector<std::vector<float>> result;
    for (size_t i = 0; i < steps.size(); i += BATCH) {
        @autoreleasepool { m->batch(steps.data() + i, int(std::min<size_t>(BATCH, steps.size() - i)), result); }
    }
    return result;
}
