export DEVELOPER_DIR ?= /Applications/Xcode.app/Contents/Developer
CXX = xcrun --sdk macosx clang++
FLAGS = -std=c++20 -O3 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation
MODEL ?= model.gguf
HEADERS = $(wildcard src/*.hpp)

all: build/agents-on-metal build/check
build/agents-on-metal: src/main.mm src/engine.mm src/tokenizer.mm $(HEADERS)
	@mkdir -p build
	$(CXX) $(FLAGS) src/main.mm src/engine.mm src/tokenizer.mm -o $@
build/check: tests/check.mm src/engine.mm src/tokenizer.mm $(HEADERS)
	@mkdir -p build
	$(CXX) $(FLAGS) tests/check.mm src/engine.mm src/tokenizer.mm -o $@
test: build/check
	./build/check $(MODEL)
clean:
	rm -rf build
.PHONY: all test clean
