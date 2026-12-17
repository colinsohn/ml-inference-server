#include "ml_inference/engine.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace ml_inference;

InferenceEngine model() {
    InferenceEngine engine;
    for (int i = 0; i < 2; ++i) {
        LinearLayer layer;
        layer.in_features = i == 0 ? 16 : 32;
        layer.out_features = i == 0 ? 32 : 4;
        layer.weights.resize(layer.in_features * layer.out_features);
        for (std::size_t j = 0; j < layer.weights.size(); ++j)
            layer.weights[j] = static_cast<float>(static_cast<int>(j % 19) - 9) / 50;
        layer.bias.assign(layer.out_features, 0.01f);
        layer.has_layer_norm = i == 0;
        layer.ln_gamma.assign(layer.out_features, 1.0f);
        layer.ln_beta.assign(layer.out_features, 0.0f);
        layer.activation = i == 0 ? ActivationType::GELU : ActivationType::RELU;
        engine.add_layer(std::move(layer));
    }
    return engine;
}

void check_events(const OperatorProfiler& profiler, std::size_t count) {
    assert(profiler.size() == count && profiler.dropped() == 0);
    std::int64_t end = 0;
    for (std::size_t i = 0; i < profiler.size(); ++i) {
        const auto& event = profiler.data()[i];
        assert(event.completed && event.start_ns >= end && event.duration_ns >= 0);
        end = event.start_ns + event.duration_ns;
    }
}

void tests() {
    const auto engine = model();
    Tensor input(3, 16, 0.25f), output(3, 4);
    ActivationArena arena(96);
    OperatorProfiler profiler(16);
    const auto* storage = profiler.data();
    const auto baseline = engine.forward_fused(input);
    engine.forward_fused_into(input, output, arena, &profiler);
    assert(output.data == baseline.data);
    check_events(profiler, 3);
    assert(profiler.data()[0].op == ProfileOp::FusedLinear);
    assert(profiler.data()[1].layer == 1);
    assert(profiler.data()[2].op == ProfileOp::Softmax);
    profiler.reset();
    const auto unfused = engine.forward_unfused(input, &profiler);
    assert(unfused.data == engine.forward_unfused(input).data);
    for (std::size_t i = 0; i < output.size(); ++i)
        assert(std::abs(output.data[i] - unfused.data[i]) < 1e-6f);
    check_events(profiler, 8);
    const ProfileOp expected[] = {ProfileOp::MatMul, ProfileOp::Bias, ProfileOp::LayerNorm,
        ProfileOp::Gelu, ProfileOp::MatMul, ProfileOp::Bias, ProfileOp::Relu, ProfileOp::Softmax};
    for (std::size_t i = 0; i < 8; ++i) assert(profiler.data()[i].op == expected[i]);
    assert(storage == profiler.data());
    OperatorProfiler small(1), zero(0);
    engine.forward_fused_into(input, output, arena, &small);
    assert(small.size() == 1 && small.dropped() == 2 && output.data == baseline.data);
    engine.forward_fused_into(input, output, arena, &zero);
    assert(zero.size() == 0 && zero.dropped() == 3);
    small.reset();
    assert(small.size() == 0 && small.dropped() == 0);
    try {
        OperatorProfiler::Scope scope(&small, ProfileOp::MatMul, 0);
        throw std::runtime_error("probe");
    } catch (const std::runtime_error&) {}
    assert(small.size() == 1 && !small.data()[0].completed);
    profiler.reset();
    try { engine.forward_fused(Tensor(1, 15), &profiler); assert(false); }
    catch (const std::invalid_argument&) {}
    assert(profiler.size() == 0);
    auto worker = [&engine] {
        OperatorProfiler local(300);
        Tensor in(1, 16, 0.5f), out(1, 4);
        ActivationArena local_arena(32);
        for (int i = 0; i < 100; ++i) engine.forward_fused_into(in, out, local_arena, &local);
        check_events(local, 300);
    };
    std::thread a(worker), b(worker); a.join(); b.join();
    std::cout << "Profiler parity, operator coverage, bounds, failure, reset and thread ownership passed\n";
}

void trace() {
    OperatorProfiler profiler(8);
    const auto engine = model();
    engine.forward_unfused(Tensor(1, 16, 0.5f), &profiler);
    std::cout << "{\"trace\":" << profiler.chrome_trace(7) << ",\"events_ns\":[";
    for (std::size_t i = 0; i < profiler.size(); ++i) {
        if (i) std::cout << ',';
        const auto& e = profiler.data()[i];
        std::cout << '[' << e.start_ns << ',' << e.duration_ns << ']';
    }
    std::cout << "]}\n";
}

void benchmark() {
    const auto engine = model();
    std::cout << "{\"schema_version\":1,\"compiler\":\"" << __VERSION__
              << "\",\"simd_backend\":\"" << simd_backend_name()
              << "\",\"model\":\"deterministic 16-32-4 GELU/LayerNorm/ReLU/Softmax\","
                 "\"warmups\":50,\"samples_per_mode\":2000,\"unit\":\"ns\",\"batches\":[";
    bool first = true;
    for (std::size_t batch : {1U, 32U}) {
        Tensor input(batch, 16, 0.25f), output(batch, 4);
        ActivationArena arena(batch * 32);
        OperatorProfiler profiler(3);
        for (int i = 0; i < 50; ++i) engine.forward_fused_into(input, output, arena);
        const auto expected = output.data;
        std::uint64_t operator_ns[3] = {};
        std::vector<double> samples[2];
        for (auto& v : samples) v.reserve(2000);
        for (int i = 0; i < 2000; ++i) {
            for (int j = 0; j < 2; ++j) {
                const int enabled = (i + j) % 2;
                profiler.reset(); // outside timing, same reset for both modes
                const auto start = OperatorProfiler::Clock::now();
                engine.forward_fused_into(input, output, arena, enabled ? &profiler : nullptr);
                const auto end = OperatorProfiler::Clock::now();
                samples[enabled].push_back(std::chrono::duration<double, std::nano>(end - start).count());
                assert(output.data == expected);
                if (enabled) {
                    check_events(profiler, 3);
                    for (std::size_t k = 0; k < 3; ++k)
                        operator_ns[k] += profiler.data()[k].duration_ns;
                }
            }
        }
        if (!first) std::cout << ',';
        first = false;
        std::cout << "{\"batch\":" << batch;
        for (int mode = 0; mode < 2; ++mode) {
            auto& v = samples[mode]; std::sort(v.begin(), v.end());
            std::cout << (mode ? ",\"enabled\":{" : ",\"disabled\":{")
                      << "\"p50_ns\":" << (v[999] + v[1000]) / 2
                      << ",\"p95_ns\":" << v[1899] << '}';
        }
        std::cout << ",\"mean_operator_ns\":[";
        for (std::size_t k = 0; k < 3; ++k) {
            if (k) std::cout << ',';
            std::cout << operator_ns[k] / 2000.0;
        }
        std::cout << "]}";
    }
    std::cout << "]}\n";
}
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--trace") trace();
    else if (argc == 2 && std::string(argv[1]) == "--benchmark") benchmark();
    else tests();
}
