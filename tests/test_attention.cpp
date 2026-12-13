#include "ml_inference/attention.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <new>
#include <string>

namespace {
std::atomic<std::size_t> allocations{0};
}
void* operator new(std::size_t size) {
    if (void* p = std::malloc(size ? size : 1)) { ++allocations; return p; }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

namespace {
using ml_inference::CausalAttentionKVCache;
template<class E, class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const E&) { rejected = true; }
    assert(rejected);
}

std::vector<float> data(std::size_t size, int salt, float scale = 1.0f) {
    std::vector<float> result(size);
    for (std::size_t i = 0; i < size; ++i)
        result[i] = static_cast<float>(static_cast<int>((i * 37 + salt) % 101) - 50) / 16.0f * scale;
    return result;
}

void test_known_heads_and_reset() {
    CausalAttentionKVCache cache(2, 2, 3);
    std::vector<float> q(4), k(4), v{1, 2, 10, 20}, out(4);
    cache.decode(q, k, v, out);
    assert(out == v);
    v = {3, 4, 30, 40};
    cache.decode(q, k, v, out);
    assert((out == std::vector<float>{2, 3, 20, 30}));
    cache.reset();
    assert(cache.token_count() == 0);
    cache.decode(q, k, v, out);
    assert(out == v); // Old sequence's cached values cannot participate.
    assert(cache.storage_bytes() == 2 * 3 * 4 * sizeof(float) + 3 * sizeof(double));
}

void test_validation_capacity_and_isolation() {
    rejects<std::invalid_argument>([]{ CausalAttentionKVCache c(0, 1, 1); });
    rejects<std::invalid_argument>([]{ CausalAttentionKVCache c(1, 0, 1); });
    rejects<std::invalid_argument>([]{ CausalAttentionKVCache c(1, 1, 0); });
    rejects<std::length_error>([]{ CausalAttentionKVCache c(std::numeric_limits<std::size_t>::max(), 2, 1); });
    rejects<std::length_error>([]{ CausalAttentionKVCache c(1, 1, std::numeric_limits<std::size_t>::max()); });
    CausalAttentionKVCache a(1, 3, 2), b(1, 3, 2);
    std::vector<float> q{1, 2, 3}, k{3, 2, 1}, v{2, 4, 6}, out(3, 99), other(3), short_input(2);
    rejects<std::invalid_argument>([&]{ a.decode(short_input, k, v, out); });
    rejects<std::invalid_argument>([&]{ a.decode(q, short_input, v, out); });
    rejects<std::invalid_argument>([&]{ a.decode(q, k, short_input, out); });
    rejects<std::invalid_argument>([&]{ a.decode(q, k, v, short_input); });
    for (auto* input : {&q, &k, &v}) {
        const float original = (*input)[1];
        for (float bad : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
            (*input)[1] = bad;
            rejects<std::invalid_argument>([&]{ a.decode(q, k, v, out); });
            assert(a.token_count() == 0 && (out == std::vector<float>{99, 99, 99}));
        }
        (*input)[1] = original;
    }
    a.decode(q, k, v, out);
    b.decode(q, k, v, other);
    assert(out == other);
    std::fill(v.begin(), v.end(), 10);
    a.decode(q, k, v, out);
    assert(b.token_count() == 1 && other != out);
    const auto saved = out;
    rejects<std::length_error>([&]{ a.decode(q, k, v, out); });
    assert(a.token_count() == 2 && out == saved);
}

void test_extreme_logits_and_aliasing() {
    CausalAttentionKVCache cache(1, 3, 2);
    const float huge = std::numeric_limits<float>::max();
    std::vector<float> q(3, huge), k(3, huge), v(3, huge), out(3);
    cache.decode(q, k, v, out);
    cache.decode(q, k, v, out);
    for (float f : out) assert(std::isfinite(f) && f == huge);
    cache.reset();
    q = {1, 2, 3}; k = {3, 2, 1}; v = {2, 4, 6};
    cache.decode(q, k, v, q); // Caller output may alias its query token.
    assert(q == v);
}

void test_zero_steady_state_allocations() {
    CausalAttentionKVCache cache(3, 5, 64);
    auto q = data(15, 3), k = data(15, 11), v = data(15, 29);
    std::vector<float> out(15);
    const auto before = allocations.load();
    for (int sequence = 0; sequence < 10; ++sequence) {
        cache.reset();
        for (int token = 0; token < 64; ++token) cache.decode(q, k, v, out);
    }
    assert(allocations.load() == before);
}

void array_json(const std::vector<float>& values) {
    std::cout << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}

void parity_fixture(std::size_t heads, std::size_t dim, std::size_t tokens, float scale) {
    const auto width = heads * dim;
    auto qs = data(tokens * width, 3, scale), ks = data(tokens * width, 11, scale), vs = data(tokens * width, 29);
    std::vector<float> q(width), k(width), v(width), out(width), outputs;
    CausalAttentionKVCache cache(heads, dim, tokens);
    for (std::size_t t = 0; t < tokens; ++t) {
        std::copy_n(qs.begin() + t * width, width, q.begin());
        std::copy_n(ks.begin() + t * width, width, k.begin());
        std::copy_n(vs.begin() + t * width, width, v.begin());
        cache.decode(q, k, v, out);
        outputs.insert(outputs.end(), out.begin(), out.end());
    }
    std::cout << "{\"heads\":" << heads << ",\"head_dim\":" << dim << ",\"tokens\":" << tokens
              << ",\"qk_scale\":" << scale << ",\"q\":";
    array_json(qs); std::cout << ",\"k\":"; array_json(ks);
    std::cout << ",\"v\":"; array_json(vs); std::cout << ",\"output\":"; array_json(outputs);
    std::cout << '}';
}

void benchmark() {
    constexpr std::size_t tokens = 128, heads = 4, dim = 16, repeats = 200;
    CausalAttentionKVCache cache(heads, dim, tokens);
    auto q = data(heads * dim, 3), k = data(heads * dim, 11), v = data(heads * dim, 29);
    std::vector<float> out(heads * dim);
    std::vector<double> timings;
    timings.reserve(repeats);
    volatile float checksum = 0;
    for (std::size_t run = 0; run < repeats + 20; ++run) {
        cache.reset();
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t token = 0; token < tokens; ++token) cache.decode(q, k, v, out);
        const auto end = std::chrono::steady_clock::now();
        checksum = checksum + out[0];
        if (run >= 20) timings.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
    }
    std::sort(timings.begin(), timings.end());
    std::cout << "{\"heads\":4,\"head_dim\":16,\"tokens_per_sequence\":128,\"warmup_sequences\":20,\"measured_sequences\":200,"
              << "\"sequence_p50_us\":" << timings[99] << ",\"sequence_p95_us\":" << timings[189]
              << ",\"storage_bytes\":" << cache.storage_bytes() << ",\"checksum\":" << checksum << '}';
}
}

int main(int argc, char** argv) {
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (argc == 2 && std::string(argv[1]) == "--parity") {
        std::cout << '[';
        parity_fixture(1, 1, 1, 1); std::cout << ',';
        parity_fixture(2, 8, 32, 1); std::cout << ',';
        parity_fixture(3, 5, 17, 1); std::cout << ',';
        parity_fixture(2, 8, 16, 1024);
        std::cout << "]\n";
    } else if (argc == 2 && std::string(argv[1]) == "--benchmark") {
        benchmark(); std::cout << '\n';
    } else {
        test_known_heads_and_reset();
        test_validation_capacity_and_isolation();
        test_extreme_logits_and_aliasing();
        test_zero_steady_state_allocations();
        std::cout << "4 attention suites passed; 640 decode calls allocated zero heap blocks\n";
    }
}
