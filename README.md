# Agents on Metal

A small inference engine for running several agents on one Mac. C++ and hand-written Metal kernels, no ML library.
It loads a Qwen3 model straight from a GGUF file (Q4_K_M) and keeps the text that agents have in common in memory once.

**Why.** Agents that work on the same document read the same long text: instructions, tools, the document itself. A
server that treats every agent as a separate chat reads and stores that text again for each one. On one machine this
decides how many agents fit.

## Results

Apple M3 (10 GPU cores, 16 GB), Qwen3 4B, Q4_K_M. Both programs ran in turns on the same file, three rounds, medians.

| | This engine | llama.cpp server |
|---|---|---|
| **Eight agents, one shared text of 3,677 tokens, 60 tokens of answer each** | **41 s** | 157 s |
| Eight agents generating at once, together | 76 tokens/s | 27 tokens/s |
| One agent generating | 24 tokens/s | 25 tokens/s |
| Reading a prompt of 512 tokens | 185 tokens/s | 308 tokens/s |

The first row is the case this engine was built for. The server read the shared text again for every agent; here it is
read once. The llama.cpp *library* can share it too (its `parallel` example does), so this compares with the server
as started by `bench/compare.py`, not with everything llama.cpp can do. The server also carries HTTP and sampling work.
llama.cpp reads prompts faster; its matrix kernel is better than mine.

**How small can the attention memory be?** The model wrote 512 tokens of answers with 16-bit memory. The same texts were
then read with smaller memories, and the predictions compared.

| Keys | Values | Per token | Same next token | Mean KL divergence |
|---|---|---|---|---|
| 16 bit | 16 bit | 144.0 KB | 100% | 0 |
| 8 bit | 8 bit | 76.5 KB | 99.2% | 0.001 |
| **8 bit** | **4 bit** | **58.5 KB** | **97.1%** | **0.008** |
| 4 bit | 8 bit | 58.5 KB | 88.7% | 0.126 |
| 4 bit | 4 bit | 40.5 KB | 86.9% | 0.170 |

Nearly all of the damage at 4 bits comes from the keys. An error in a key goes through the softmax and moves the
attention itself; an error in a value is averaged over many tokens. With 8-bit keys and 4-bit values the eight agents
above need 297 MB instead of 731 MB, and 4.4 GB if every agent kept its own 16-bit copy. This is one text and one model,
and the 4-bit format is a simple one (one scale per 32 numbers).

## How it works

- **`gguf.hpp`** maps the file into memory. The GPU reads the 4-bit and 6-bit weights in the file's own layout; nothing is converted or copied.
- **`kernels.metal`** holds everything that runs on the GPU:
  - *Matrix times vector* for a single token. 32 lanes each take 8 of every 256 weights and compute 4 rows at once.
  - *Matrix times many vectors* for prompts and groups of agents. A tile of 64 x 32 weights is decoded once into fast threadgroup memory and used for all vectors. With 8 or fewer vectors the four SIMD groups split the weights instead of the vectors, so a small group of agents does not pay for a tile of 32.
  - *Attention* computes the softmax while it reads, so it needs no score buffer. Four SIMD groups split the pages and their parts are merged.
- **`engine.mm`** stores the attention memory in pages of 32 tokens with a reference count. `fork` gives a second agent the same pages; a page is copied only when an agent writes to a page that others still use.
- **`reference.hpp`** is the same model in plain C++ without the GPU. `make test` compares the two on the real model: the largest difference in any of 151,936 logits over 12 positions is 0.008 (4B and 8B), and all 12 predictions agree. It also checks that forks do not disturb each other and that every page is given back.

## Run it

Needs an Apple silicon Mac with Xcode. The kernels are compiled at start-up, so the Metal toolchain download is not needed.

    make
    ln -s /path/to/Qwen3-4B-Q4_K_M.gguf model.gguf
    make test
    ./build/agents-on-metal model.gguf agents examples/shared.txt examples/questions.txt 150 8
    ./build/agents-on-metal model.gguf bench 512 16
    ./build/agents-on-metal model.gguf kvcheck examples/shared.txt examples/questions.txt

The example gives eight agents the same amended Turkish advertising regulation (3,677 tokens) and one business each.

## Limits

- Qwen3 only, Q4_K_M files only, greedy decoding, no server.
- Long prompts are read more slowly than in llama.cpp.
- The test uses 12 tokens against the reference; longer texts were only read by eye.
- One Mac without a break for cooling, so speeds vary by about 20% between runs. Other chips were not tried.
- Written with an AI coding assistant under my direction.
