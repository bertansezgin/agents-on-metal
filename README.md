# Agents on Metal

A small inference engine for running several agents on one Mac. C++ and its own Metal kernels, no ML library. The code was written with an AI coding assistant (Claude Code) under my direction.
It loads a Qwen3 model straight from a GGUF file (Q4_K_M) and keeps the text that agents have in common in memory once.

**Why.** Agents that work on the same document read the same long text: instructions, tools, the document itself. A
server that treats every agent as a separate chat reads and stores that text again for each one. On one machine this
decides how many agents fit.

## Results

Apple M3 (10 GPU cores, 16 GB), Qwen3 4B, Q4_K_M.

**What sharing is worth.** Eight agents, one shared text of 3,677 tokens, 60 tokens of answer each, 8-bit keys and 4-bit values, one run each:

| | Whole job | Attention memory |
|---|---|---|
| **Shared text stored once** | **40 s** | **282 MB** |
| Every agent reads and keeps its own copy | 262 s | 1,810 MB |

**Next to llama.cpp's server** (Ollama 0.34.4 build; both programs in turns, three rounds, medians, 16-bit memory):

| | This engine | llama-server |
|---|---|---|
| Reading a prompt of 512 tokens | 181 tokens/s | **312 tokens/s** |
| One agent generating | 23 tokens/s | **28 tokens/s** |
| Eight agents generating after 512 tokens, together | **76 tokens/s** | 27 tokens/s |
| The job above | **39 s** | 156 s |

Read the last row with care. The server took so long because it read the shared text again for all eight agents; saving
one slot and restoring it into the others did not stop that in this build. The llama.cpp library can share a prefix (its
`parallel` example does). At the server's own speeds the job would then take about 30 s, so the gain comes from sharing,
not from faster kernels. The server also carries HTTP and sampling work. The Mac was not left to cool between runs, and
speeds of the same program differed by up to a third.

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
attention itself; an error in a value is averaged over many tokens. The texts were the 16-bit
answers, so differences could not build up as they do when a model writes freely. This is one text and one model, and the 4-bit format is a simple one (one scale per 32 numbers).

## How it works

- **`gguf.hpp`** maps the file into memory. The GPU reads the 4-bit and 6-bit weights in the file's own layout; nothing is converted or copied.
- **`kernels.metal`** holds everything that runs on the GPU:
  - *Matrix times vector* for a single token. 32 lanes each take 8 of every 256 weights and compute 4 rows at once.
  - *Matrix times many vectors* for prompts and groups of agents. A tile of 64 x 32 weights is decoded once into fast threadgroup memory and used for all vectors. With 8 or fewer vectors the four SIMD groups split the weights instead of the vectors, so a small group of agents does not pay for a tile of 32.
  - *Attention* computes the softmax while it reads, so it needs no score buffer. Four SIMD groups split the pages and their parts are merged.
- **`engine.mm`** stores the attention memory in pages of 32 tokens with a reference count. `fork` gives a second agent the same pages; a page is copied only when an agent writes to a page that others still use.
- **`reference.hpp`** is the same model in plain C++ without the GPU. `make test` compares the two on the real model over 203 tokens, which fill several pages: all 203 predictions agree and the largest difference in any logit is 0.024 (`results/check-4b.txt`). It also checks that forks do not disturb each other and that every page is given back.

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
- One Mac; other chips were not tried.
