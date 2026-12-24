// Reads a GGUF model file by mapping it into memory. Weights stay in the file's own 4-bit and 6-bit formats.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

enum Type : uint32_t { F32 = 0, F16 = 1, Q4_K = 12, Q6_K = 14 };

struct Tensor {
    Type type;
    uint64_t cols, rows;  // GGUF lists the row length first
    size_t offset;        // from the start of the file
    size_t row_bytes() const { return type == F32 ? cols * 4 : type == F16 ? cols * 2 : cols / 256 * (type == Q4_K ? 144 : 210); }
};

struct Gguf {
    uint8_t* data = nullptr;
    size_t size = 0, mapped = 0;
    std::unordered_map<std::string, Tensor> tensors;
    std::unordered_map<std::string, double> numbers;
    std::unordered_map<std::string, std::string> strings;
    std::vector<std::string> tokens, merges;
    std::vector<int32_t> token_types;

    explicit Gguf(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st)) throw std::runtime_error("cannot open " + path);
        size = st.st_size;
        size_t page = getpagesize();
        mapped = (size + page - 1) / page * page;  // Metal wants whole pages
        data = static_cast<uint8_t*>(mmap(nullptr, mapped, PROT_READ, MAP_SHARED, fd, 0));
        close(fd);
        if (data == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        parse();
    }
    ~Gguf() { munmap(data, mapped); }
    Gguf(const Gguf&) = delete;

    const Tensor& tensor(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    double number(const std::string& key) const {
        auto it = numbers.find(key);
        if (it == numbers.end()) throw std::runtime_error("missing key " + key);
        return it->second;
    }

private:
    size_t at = 0;
    template <class T> T read() {
        if (at + sizeof(T) > size) throw std::runtime_error("file ends too early");
        T v;
        memcpy(&v, data + at, sizeof(T));
        at += sizeof(T);
        return v;
    }
    std::string text() {
        uint64_t n = read<uint64_t>();
        if (n > size - at) throw std::runtime_error("file ends too early");
        std::string s(reinterpret_cast<char*>(data + at), n);
        at += n;
        return s;
    }
    double scalar(uint32_t t) {
        switch (t) {
            case 0: return read<uint8_t>();
            case 1: return read<int8_t>();
            case 2: return read<uint16_t>();
            case 3: return read<int16_t>();
            case 4: return read<uint32_t>();
            case 5: return read<int32_t>();
            case 6: return read<float>();
            case 7: return read<uint8_t>();
            case 10: return double(read<uint64_t>());
            case 11: return double(read<int64_t>());
            case 12: return read<double>();
        }
        throw std::runtime_error("unknown value type");
    }
    void parse() {
        if (read<uint32_t>() != 0x46554747) throw std::runtime_error("not a GGUF file");
        if (read<uint32_t>() < 2) throw std::runtime_error("GGUF version is too old");
        uint64_t n_tensors = read<uint64_t>(), n_keys = read<uint64_t>();
        for (uint64_t i = 0; i < n_keys; i++) {
            std::string key = text();
            uint32_t t = read<uint32_t>();
            if (t == 8) {
                strings[key] = text();
            } else if (t == 9) {
                uint32_t e = read<uint32_t>();
                uint64_t n = read<uint64_t>();
                for (uint64_t j = 0; j < n; j++) {
                    if (e == 8) {
                        std::string s = text();
                        if (key == "tokenizer.ggml.tokens") tokens.push_back(std::move(s));
                        else if (key == "tokenizer.ggml.merges") merges.push_back(std::move(s));
                    } else {
                        double v = scalar(e);
                        if (key == "tokenizer.ggml.token_type") token_types.push_back(int32_t(v));
                    }
                }
            } else {
                numbers[key] = scalar(t);
            }
        }
        std::vector<std::pair<std::string, Tensor>> list;
        for (uint64_t i = 0; i < n_tensors; i++) {
            std::string name = text();
            uint32_t dims = read<uint32_t>();
            uint64_t d[4] = {1, 1, 1, 1};
            for (uint32_t k = 0; k < dims && k < 4; k++) d[k] = read<uint64_t>();
            Type type = Type(read<uint32_t>());
            list.push_back({name, {type, d[0], d[1], size_t(read<uint64_t>())}});
        }
        size_t align = numbers.count("general.alignment") ? size_t(numbers["general.alignment"]) : 32;
        size_t base = (at + align - 1) / align * align;
        for (auto& [name, t] : list) {
            if (t.type != F32 && t.type != F16 && t.type != Q4_K && t.type != Q6_K) throw std::runtime_error(name + ": only F32, F16, Q4_K and Q6_K weights are supported (a Q4_K_M file)");
            t.offset += base;
            if (t.offset + t.row_bytes() * t.rows > size) throw std::runtime_error(name + " lies outside the file");
            tensors[name] = t;
        }
    }
};
