#include "ml_inference/engine.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void test_matmul_and_activations() {
    // 2x3 input * 2x3 weights^T + bias(2)
    const float input[6] = {
        1.0f, 2.0f, 3.0f,
        -1.0f, 0.5f, 2.0f
    };
    const float weights[6] = {
        0.5f, -0.5f, 1.0f,   // out 0
        -1.0f, 2.0f, 0.25f   // out 1
    };
    const float bias[2] = {0.1f, -0.2f};
    float output[4] = {0.0f};

    ml_inference::op_matmul_bias(input, 2, 3, weights, bias, 2, output);

    // Row 0, Out 0: 1*0.5 + 2*(-0.5) + 3*1.0 + 0.1 = 2.6
    // Row 0, Out 1: 1*(-1) + 2*2 + 3*0.25 - 0.2 = 3.55
    assert(std::abs(output[0] - 2.6f) < 1e-6f);
    assert(std::abs(output[1] - 3.55f) < 1e-6f);

    ml_inference::op_relu_inplace(output, 4);
    for (float v : output) {
        assert(v >= 0.0f);
    }
}

void test_layer_norm_invariance() {
    std::vector<float> row = {2.0f, 4.0f, 6.0f, 8.0f};
    std::vector<float> gamma = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> beta = {0.0f, 0.0f, 0.0f, 0.0f};

    ml_inference::op_layer_norm_inplace(row.data(), 1, 4, gamma.data(), beta.data(), 1e-6f);

    float mean = 0.0f;
    float var = 0.0f;
    for (float v : row) {
        mean += v;
        var += v * v;
    }
    mean /= 4.0f;
    var /= 4.0f;
    assert(std::abs(mean) < 1e-6f);
    assert(std::abs(var - 1.0f) < 1e-4f);
}

void test_softmax_numerical_stability() {
    std::vector<float> extreme_logits = {1000.0f, 1001.0f, 999.0f};
    ml_inference::op_softmax_inplace(extreme_logits.data(), 1, 3);
    float sum = 0.0f;
    for (float p : extreme_logits) {
        assert(std::isfinite(p));
        assert(p > 0.0f && p < 1.0f);
        sum += p;
    }
    assert(std::abs(sum - 1.0f) < 1e-6f);
    assert(extreme_logits[1] > extreme_logits[0]);
    assert(extreme_logits[0] > extreme_logits[2]);
}

void test_fused_vs_unfused_graph_equivalence_and_arena_zero_growth() {
    ml_inference::InferenceEngine engine;

    ml_inference::LinearLayer l1;
    l1.in_features = 4;
    l1.out_features = 6;
    l1.has_layer_norm = true;
    l1.activation = ml_inference::ActivationType::GELU;
    l1.weights.resize(24);
    for (std::size_t i = 0; i < 24; ++i) {
        l1.weights[i] = static_cast<float>(static_cast<int>(i) - 10) * 0.1f;
    }
    l1.bias = {0.1f, -0.2f, 0.05f, 0.3f, -0.1f, 0.2f};
    l1.ln_gamma = {1.1f, 0.9f, 1.0f, 1.05f, 0.95f, 1.0f};
    l1.ln_beta = {0.01f, -0.02f, 0.0f, 0.03f, -0.01f, 0.0f};

    ml_inference::LinearLayer l2;
    l2.in_features = 6;
    l2.out_features = 3;
    l2.has_layer_norm = false;
    l2.activation = ml_inference::ActivationType::NONE;
    l2.weights.resize(18);
    for (std::size_t i = 0; i < 18; ++i) {
        l2.weights[i] = static_cast<float>(static_cast<int>(i) - 8) * 0.15f;
    }
    l2.bias = {-0.1f, 0.25f, 0.05f};

    engine.add_layer(l1);
    engine.add_layer(l2);

    ml_inference::Tensor input(5, 4);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input.data[i] = static_cast<float>(static_cast<int>(i) - 9) * 0.2f;
    }

    auto unfused = engine.forward_unfused(input);
    ml_inference::ActivationArena arena(1024);
    ml_inference::Tensor fused(5, 3);
    engine.forward_fused_into(input, fused, arena);

    const std::size_t first_used = arena.used_floats();
    assert(first_used == 5 * 6);

    // Second pass reuses the exact same arena buffer without growing capacity
    engine.forward_fused_into(input, fused, arena);
    assert(arena.used_floats() == first_used);
    assert(arena.peak_used_floats() == first_used);
    assert(arena.capacity_floats() == 1024);
    assert(arena.reset_count() == 2);
    assert(arena.allocation_calls() == 2);
    assert(arena.heap_reallocations() == 0);

    for (std::size_t i = 0; i < fused.size(); ++i) {
        assert(std::abs(fused.data[i] - unfused.data[i]) < 1e-6f);
    }

    // Verify invalid input shape throws std::invalid_argument
    ml_inference::Tensor bad_input(2, 5);
    bool threw = false;
    try {
        (void)engine.forward_fused(bad_input);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void test_onnx_static_shape_inference_verifier() {
    auto engine = ml_inference::InferenceEngine::load_from_binary("artifacts/fraud_scorer_v1.bin");
    engine.verify_onnx_json_topology("artifacts/fraud_scorer_v1.onnx.json");
    assert(engine.num_layers() == 3);
    assert(engine.input_dim() == 16);
    assert(engine.output_dim() == 4);
}

void test_aot_graph_pattern_fusion_and_dynamic_batcher() {
    // Build a 9-node primitive computation graph:
    // Block 1: MatMul(4->6) -> Add(6) -> LayerNorm(6) -> Gelu
    // Block 2: MatMul(6->3) -> Add(3) -> Relu
    // Block 3: MatMul(3->2) -> Add(2) -> Softmax
    ml_inference::ComputationGraph graph;
    graph.checksum = 123456789u;

    ml_inference::GraphNode mm1{"mm1", "MatMul", 4, 6, std::vector<float>(24, 0.1f), {}, {}, {}};
    ml_inference::GraphNode add1{"add1", "Add", 6, 6, {}, std::vector<float>(6, 0.05f), {}, {}};
    ml_inference::GraphNode ln1{"ln1", "LayerNorm", 6, 6, {}, {}, std::vector<float>(6, 1.0f), std::vector<float>(6, 0.0f)};
    ml_inference::GraphNode gelu1{"gelu1", "Gelu", 6, 6, {}, {}, {}, {}};

    ml_inference::GraphNode mm2{"mm2", "MatMul", 6, 3, std::vector<float>(18, -0.08f), {}, {}, {}};
    ml_inference::GraphNode add2{"add2", "Add", 3, 3, {}, {0.1f, -0.1f, 0.2f}, {}, {}};
    ml_inference::GraphNode relu2{"relu2", "Relu", 3, 3, {}, {}, {}, {}};

    ml_inference::GraphNode mm3{"mm3", "MatMul", 3, 2, {0.2f, -0.1f, 0.3f, -0.2f, 0.4f, 0.1f}, {}, {}, {}};
    ml_inference::GraphNode add3{"add3", "Add", 2, 2, {}, {0.0f, 0.05f}, {}, {}};
    ml_inference::GraphNode sm{"sm", "Softmax", 2, 2, {}, {}, {}, {}};

    graph.nodes = {mm1, add1, ln1, gelu1, mm2, add2, relu2, mm3, add3, sm};

    ml_inference::FusionStats stats{};
    auto engine = ml_inference::InferenceEngine::compile_from_graph(graph, &stats);
    assert(stats.input_nodes == 10);
    assert(stats.fused_layers == 3);
    assert(stats.eliminated_intermediate_tensors == 6);
    assert(stats.fused_bias_ops == 3);
    assert(stats.fused_layernorm_ops == 1);
    assert(stats.fused_activation_ops == 2);
    assert(stats.has_terminal_softmax);
    assert(engine.num_layers() == 3);
    assert(engine.input_dim() == 4);
    assert(engine.output_dim() == 2);

    // Verify DynamicBatcher coalescing and deadline shedding
    ml_inference::DynamicBatcher batcher(engine, /*max_batch_size=*/4, /*max_queue_delay_us=*/500);
    batcher.enqueue({101, /*arrival_time_us=*/100, {0.1f, 0.2f, 0.3f, 0.4f}});  // wait at t=700 is 600us (> 500us) -> shed!
    batcher.enqueue({102, /*arrival_time_us=*/350, {0.5f, -0.2f, 0.1f, 0.0f}}); // wait at t=700 is 350us -> executed
    batcher.enqueue({103, /*arrival_time_us=*/450, {-0.1f, 0.4f, 0.2f, -0.3f}}); // wait at t=700 is 250us -> executed

    // At t=500us, oldest arrival=100 has wait=400us (<500us) and queue size=3 (<4) -> no flush yet
    auto early = batcher.flush_due(500, /*force_all=*/false);
    assert(early.empty());

    // At t=700us, deadline trigger fires: req 101 is shed, reqs 102 & 103 execute in 1 coalesced batch
    auto responses = batcher.flush_due(700, /*force_all=*/false);
    assert(responses.size() == 3);
    assert(responses[0].request_id == 101 && responses[0].shed_due_to_deadline);
    assert(responses[1].request_id == 102 && !responses[1].shed_due_to_deadline && responses[1].probabilities.size() == 2);
    assert(responses[2].request_id == 103 && !responses[2].shed_due_to_deadline && responses[2].probabilities.size() == 2);

    auto summary = batcher.summary();
    assert(summary.requests_submitted == 3);
    assert(summary.requests_completed == 2);
    assert(summary.requests_shed == 1);
    assert(summary.batches_executed == 1);
    assert(std::abs(summary.mean_batch_size - 2.0) < 1e-9);
    assert(summary.arena_heap_reallocations == 0);
}

void test_hardware_simd_matmul_microkernel_parity() {
    const std::string backend = ml_inference::simd_backend_name();
    assert(!backend.empty());

    // Use unaligned odd dimensions (batch=5, in=37, out=19) to exercise both SIMD vector lanes and scalar tail loops
    const std::size_t batch = 5;
    const std::size_t in_dim = 37;
    const std::size_t out_dim = 19;

    std::vector<float> input(batch * in_dim);
    std::vector<float> weights(out_dim * in_dim);
    std::vector<float> bias(out_dim);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = std::sin(static_cast<float>(i) * 0.17f);
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.25f;
    }
    for (std::size_t i = 0; i < bias.size(); ++i) {
        bias[i] = static_cast<float>(i) * 0.03f - 0.2f;
    }

    std::vector<float> out_simd(batch * out_dim, 0.0f);
    std::vector<float> out_scalar(batch * out_dim, 0.0f);

    ml_inference::op_matmul_bias(
        input.data(), batch, in_dim, weights.data(), bias.data(), out_dim, out_simd.data()
    );
    ml_inference::op_matmul_bias_scalar(
        input.data(), batch, in_dim, weights.data(), bias.data(), out_dim, out_scalar.data()
    );

    for (std::size_t i = 0; i < out_simd.size(); ++i) {
        assert(std::fabs(out_simd[i] - out_scalar[i]) < 1e-5f);
    }
}

void test_model_registry_hot_reload_and_worker_pool_concurrency_and_shedding() {
    auto engine_v1 = std::make_shared<ml_inference::InferenceEngine>(
        ml_inference::InferenceEngine::load_from_binary("artifacts/fraud_scorer_v1.bin")
    );
    auto registry = std::make_shared<ml_inference::ModelRegistry>();
    registry->register_model("fraud_scorer", engine_v1);
    assert(registry->list_models().size() == 1);
    assert(registry->get_model("fraud_scorer") == engine_v1);
    assert(registry->get_model("nonexistent") == nullptr);

    // 1. Concurrent inference across 4 worker threads with per-worker ActivationArenas
    ml_inference::ModelServingPool pool(registry, /*num_workers=*/4, /*max_queue_depth=*/128);
    std::vector<float> sample(engine_v1->input_dim(), 0.25f);
    ml_inference::Tensor ref_in(1, engine_v1->input_dim());
    ref_in.data = sample;
    ml_inference::Tensor ref_out = engine_v1->forward_fused(ref_in);

    std::vector<std::future<ml_inference::WorkerResult>> futures;
    futures.reserve(64);
    for (int i = 0; i < 64; ++i) {
        futures.push_back(pool.submit_async("fraud_scorer", sample, /*timeout_us=*/500000));
    }
    for (auto& f : futures) {
        auto res = f.get();
        assert(res.status == ml_inference::WorkerStatus::OK);
        assert(res.probabilities.size() == ref_out.cols);
        for (std::size_t c = 0; c < res.probabilities.size(); ++c) {
            assert(std::fabs(res.probabilities[c] - ref_out.data[c]) < 1e-6f);
        }
    }

    // 2. Deadline cancellation (timeout_us=0) and invalid input / missing model status codes
    auto deadline_res = pool.submit_sync("fraud_scorer", sample, /*timeout_us=*/0);
    assert(deadline_res.status == ml_inference::WorkerStatus::DEADLINE_EXCEEDED);

    auto bad_dim_res = pool.submit_sync("fraud_scorer", {1.0f, 2.0f}, /*timeout_us=*/50000);
    assert(bad_dim_res.status == ml_inference::WorkerStatus::INVALID_INPUT);

    auto missing_res = pool.submit_sync("unknown_model", sample, /*timeout_us=*/50000);
    assert(missing_res.status == ml_inference::WorkerStatus::MODEL_NOT_FOUND);

    // 3. Atomic hot-reload in ModelRegistry (swap in a brand-new 2-class model under the same name)
    auto engine_v2 = std::make_shared<ml_inference::InferenceEngine>();
    ml_inference::LinearLayer l2;
    l2.in_features = 16;
    l2.out_features = 2;
    l2.weights.assign(32, 0.1f);
    l2.bias = {0.2f, -0.2f};
    engine_v2->add_layer(std::move(l2));
    registry->register_model("fraud_scorer", engine_v2);

    auto reloaded_res = pool.submit_sync("fraud_scorer", sample, /*timeout_us=*/500000);
    assert(reloaded_res.status == ml_inference::WorkerStatus::OK);
    assert(reloaded_res.probabilities.size() == 2);
    assert(reloaded_res.predicted_class == 0);

    auto metrics = pool.metrics();
    assert(metrics.requests_completed == 65);
    assert(metrics.requests_shed_deadline == 1);
    assert(metrics.total_arena_heap_reallocations == 0);

    // Bounded batch rows share the same queued deadline and atomic output.
    std::vector<float> batch;
    for(int i=0;i<4;++i) batch.insert(batch.end(),sample.begin(),sample.end());
    auto batch_result = pool.submit_sync("fraud_scorer", batch, 500000, 4);
    auto expected_batch = engine_v2->forward_fused(ref_in);
    assert(batch_result.status == ml_inference::WorkerStatus::OK);
    assert(batch_result.probabilities.size() == 4*expected_batch.size());
    for(size_t i=0;i<batch_result.probabilities.size();++i)
        assert(std::abs(batch_result.probabilities[i]-expected_batch.data[i%expected_batch.size()])<1e-6);
    for(size_t rows : {size_t(0),size_t(17)})
        assert(pool.submit_sync("fraud_scorer", batch, 500000, rows).status == ml_inference::WorkerStatus::INVALID_INPUT);
    assert(pool.submit_sync("fraud_scorer", batch, 0, 4).status == ml_inference::WorkerStatus::DEADLINE_EXCEEDED);
    batch.pop_back();
    assert(pool.submit_sync("fraud_scorer", batch, 500000, 4).status == ml_inference::WorkerStatus::INVALID_INPUT);

    // 4. Deterministic overload shedding when max_queue_depth == 0
    ml_inference::ModelServingPool zero_q_pool(registry, /*num_workers=*/1, /*max_queue_depth=*/0);
    auto shed_res = zero_q_pool.submit_sync("fraud_scorer", sample, /*timeout_us=*/50000);
    assert(shed_res.status == ml_inference::WorkerStatus::OVERLOAD_SHED);
    assert(zero_q_pool.metrics().requests_shed_overload == 1);
    std::vector<float> bounded_batch;
    for(int i=0;i<4;++i) bounded_batch.insert(bounded_batch.end(),sample.begin(),sample.end());
    assert(zero_q_pool.submit_sync("fraud_scorer",bounded_batch,50000,4).status == ml_inference::WorkerStatus::OVERLOAD_SHED);
    assert(zero_q_pool.metrics().requests_shed_overload == 2);
}

}  // namespace

int main() {
    test_matmul_and_activations();
    test_layer_norm_invariance();
    test_softmax_numerical_stability();
    test_fused_vs_unfused_graph_equivalence_and_arena_zero_growth();
    test_onnx_static_shape_inference_verifier();
    test_aot_graph_pattern_fusion_and_dynamic_batcher();
    test_hardware_simd_matmul_microkernel_parity();
    test_model_registry_hot_reload_and_worker_pool_concurrency_and_shedding();
    std::cout << "[PASS] All C++17 inference engine unit tests succeeded (8/8 suites, SIMD backend="
              << ml_inference::simd_backend_name() << ").\n";
    return 0;
}
