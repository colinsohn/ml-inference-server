CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Iinclude

all: build/test_attention build/test_profiler build/ml-infer-cli build/test_engine build/test_worker_pool build/test_quantization build/cross_runtime_probe


build/ml-infer-cli: src/engine.cpp src/http_server.cpp src/main.cpp include/ml_inference/engine.hpp include/ml_inference/http_server.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -pthread src/engine.cpp src/http_server.cpp src/main.cpp -o build/ml-infer-cli

build/test_engine: src/engine.cpp tests/test_engine.cpp include/ml_inference/engine.hpp include/ml_inference/profiler.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -pthread src/engine.cpp tests/test_engine.cpp -o build/test_engine

build/test_worker_pool: src/engine.cpp src/worker_pool.cpp tests/test_worker_pool.cpp include/ml_inference/engine.hpp include/ml_inference/worker_pool.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -pthread src/engine.cpp src/worker_pool.cpp tests/test_worker_pool.cpp -o build/test_worker_pool

build/test_quantization: src/inference_engine.cpp tests/test_quantization.cpp include/inference_engine.hpp
	@mkdir -p build
	$(CXX) -std=c++20 -O3 -Wall -Wextra -Werror -pthread -Iinclude src/inference_engine.cpp tests/test_quantization.cpp -o build/test_quantization

build/cross_runtime_probe: src/inference_engine.cpp tests/cross_runtime_probe.cpp include/inference_engine.hpp
	@mkdir -p build
	$(CXX) -std=c++20 -O3 -Wall -Wextra -Werror -pthread -Iinclude src/inference_engine.cpp tests/cross_runtime_probe.cpp -o build/cross_runtime_probe

test: all
	python3 -B scripts/build_and_test.py

clean:
	rm -rf build artifacts/*.bin

build/test_profiler: src/engine.cpp tests/test_profiler.cpp include/ml_inference/engine.hpp include/ml_inference/profiler.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Werror -pthread src/engine.cpp tests/test_profiler.cpp -o build/test_profiler

# Profiler is included transitively by the C++17 engine header.
build/ml-infer-cli build/test_engine build/test_worker_pool: include/ml_inference/profiler.hpp

build/test_attention: tests/test_attention.cpp include/ml_inference/attention.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -Werror -pthread tests/test_attention.cpp -o build/test_attention
