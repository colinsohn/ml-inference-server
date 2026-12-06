#include "ml_inference/worker_pool.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace ml_inference;
namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
InferenceEngine model() {
    InferenceEngine engine;
    LinearLayer a;
    a.in_features = 16; a.out_features = 32;
    a.weights.resize(16 * 32); a.bias.resize(32, 0.01f);
    for (std::size_t i = 0; i < a.weights.size(); ++i) a.weights[i] = (int(i % 17) - 8) * 0.01f;
    a.activation = ActivationType::RELU;
    engine.add_layer(a);
    LinearLayer b;
    b.in_features = 32; b.out_features = 4;
    b.weights.resize(32 * 4); b.bias.resize(4, 0.02f);
    for (std::size_t i = 0; i < b.weights.size(); ++i) b.weights[i] = (int(i % 13) - 6) * 0.02f;
    engine.add_layer(b);
    return engine;
}
Tensor input(std::size_t rows = 1, float value = 0.5f) { return Tensor(rows, 16, value); }
void parity(const Tensor& got, const Tensor& expected) {
    require(got.rows == expected.rows && got.cols == expected.cols, "output shape");
    require(got.data.size() == expected.data.size(), "output storage");
    for (std::size_t i = 0; i < got.size(); ++i)
        require(std::isfinite(got.data[i]) && std::abs(got.data[i] - expected.data[i]) < 1e-6f, "serial parity");
}
template <class F> void invalid(F action) {
    bool caught = false;
    try { action(); } catch (const std::invalid_argument&) { caught = true; }
    require(caught, "invalid configuration/input must throw");
}
void test_validation() {
    invalid([] { InferenceWorkerPool p(model(), 0, 1); });
    invalid([] { InferenceWorkerPool p(model(), 1, 0); });
    invalid([] { InferenceWorkerPool p(model(), 1, 1, 0); });
    invalid([] { InferenceWorkerPool p(model(), 1, 1, 1, 0); });
    invalid([] { InferenceWorkerPool p(InferenceEngine{}, 1, 1); });
    InferenceWorkerPool pool(model(), 1, 2, 2);
    invalid([&] { pool.submit(Tensor(1, 15)); });
    invalid([&] { pool.submit(input(3)); });
    invalid([&] { pool.submit(input(0)); });
    auto malformed = input(); malformed.data.pop_back();
    invalid([&] { pool.submit(malformed); });
    require(pool.stats().accepted == 0, "invalid requests not admitted");
}
void test_bounded_admission_and_lifecycle() {
    InferenceWorkerPool pool(model(), 2, 2);
    auto a = pool.submit(input()); auto b = pool.submit(input());
    auto c = pool.submit(input());
    require(c.result.get().status == RequestStatus::overloaded, "full queue must reject");
    require(pool.stats().queued == 2, "queue bound before start");
    pool.start(); pool.start();
    require(a.result.get().status == RequestStatus::completed, "first completes");
    require(b.result.get().status == RequestStatus::completed, "second completes");
    pool.shutdown(); pool.shutdown();
    auto s = pool.stats();
    require(s.accepted == 2 && s.completed == 2 && s.rejected == 1, "accounting");
    require(s.peak_queued == 2 && s.peak_active <= 2 && !s.active && !s.queued, "worker/queue bounds");
}
void test_cancellation_and_deadlines() {
    InferenceWorkerPool pool(model(), 2, 64);
    std::vector<RequestHandle> requests;
    for (int i = 0; i < 60; ++i) {
        requests.push_back(pool.submit(input(), i % 3 == 1 ? InferenceWorkerPool::Clock::now() -
            std::chrono::seconds(1) : InferenceWorkerPool::Clock::time_point::max()));
        if (i % 3 == 0) requests.back().cancel();
    }
    pool.start();
    for (int i = 0; i < 60; ++i) {
        auto result = requests[i].result.get();
        auto expected = i % 3 == 0 ? RequestStatus::cancelled :
            i % 3 == 1 ? RequestStatus::deadline_exceeded : RequestStatus::completed;
        require(result.status == expected, "cancel/deadline terminal status");
        if (expected != RequestStatus::completed) require(result.output.size() == 0, "no invalid result leakage");
        requests[i].cancel();  // Late cancellation cannot mutate an already delivered result.
        require(result.status == expected, "late cancellation");
    }
    pool.shutdown();
    auto s = pool.stats();
    require(s.completed == 20 && s.cancelled == 20 && s.expired == 20 && s.failed == 0, "terminal accounting");
}
void test_shutdown_resolves_pending() {
    RequestHandle pending;
    {
        InferenceWorkerPool pool(model(), 1, 2);
        pending = pool.submit(input());
        std::thread a([&] { pool.shutdown(); });
        std::thread b([&] { pool.shutdown(); });
        a.join(); b.join();
        require(pool.submit(input()).result.get().status == RequestStatus::stopped, "reject after stop");
        bool caught = false;
        try { pool.start(); } catch (const std::logic_error&) { caught = true; }
        require(caught, "cannot restart");
    }
    require(pending.result.get().status == RequestStatus::cancelled, "pending future resolved");
    RequestHandle destructor_pending;
    {
        InferenceWorkerPool pool(model(), 1, 1);
        destructor_pending = pool.submit(input());
    }
    require(destructor_pending.result.get().status == RequestStatus::cancelled, "destructor cancels queue");
}
void test_failure_isolation() {
    InferenceWorkerPool pool(model(), 1, 2, 64, 1);  // First hidden layer exceeds arena.
    auto a = pool.submit(input()); auto b = pool.submit(input());
    pool.start();
    for (auto* request : {&a, &b}) {
        auto result = request->result.get();
        require(result.status == RequestStatus::failed && !result.error.empty() && result.output.size() == 0,
                "engine exception becomes per-request failure");
    }
    pool.shutdown();
    require(pool.stats().failed == 2, "worker survives inference exception");
}
void test_parallel_producers_and_arena_isolation() {
    InferenceWorkerPool pool(model(), 4, 256, 8);
    pool.start();
    std::vector<std::thread> producers;
    std::vector<std::future<bool>> outcomes;
    for (int producer = 0; producer < 4; ++producer) {
        std::promise<bool> promise;
        outcomes.push_back(promise.get_future());
        producers.emplace_back([&, producer, promise = std::move(promise)]() mutable {
            try {
                std::vector<RequestHandle> handles;
                for (int i = 0; i < 50; ++i) handles.push_back(pool.submit(input(8, 0.01f * (i + producer))));
                auto serial = model();
                for (int i = 0; i < 50; ++i) {
                    auto result = handles[i].result.get();
                    require(result.status == RequestStatus::completed, "parallel completion");
                    parity(result.output, serial.forward_fused(input(8, 0.01f * (i + producer))));
                }
                promise.set_value(true);
            } catch (...) { promise.set_exception(std::current_exception()); }
        });
    }
    for (auto& thread : producers) thread.join();
    for (auto& outcome : outcomes) require(outcome.get(), "producer outcome");
    pool.shutdown();
    auto s = pool.stats();
    require(s.completed == 200 && s.accepted == 200 && !s.failed && !s.rejected, "parallel accounting");
    require(s.peak_active <= 4 && s.peak_queued <= 256 && !s.arena_heap_reallocations, "bounded independent arenas");
}
void test_live_cancellation_and_shutdown() {
    InferenceWorkerPool pool(model(), 4, 128, 8);
    std::vector<RequestHandle> handles;
    for (int i = 0; i < 128; ++i) handles.push_back(pool.submit(input(8)));
    pool.start();
    for (auto& handle : handles) handle.cancel();
    std::thread shutdown_a([&] { pool.shutdown(); });
    std::thread shutdown_b([&] { pool.shutdown(); });
    shutdown_a.join(); shutdown_b.join();
    const auto expected = model().forward_fused(input(8));
    for (auto& handle : handles) {
        const auto result = handle.result.get();
        require(result.status == RequestStatus::completed || result.status == RequestStatus::cancelled,
                "live cancellation/shutdown resolves every request exactly once");
        if (result.status == RequestStatus::completed) parity(result.output, expected);
        else require(result.output.size() == 0, "cancelled output suppressed");
    }
    auto s = pool.stats();
    require(s.completed + s.cancelled == 128 && !s.active && !s.queued, "live shutdown drains accounting");
}

void benchmark() {
    constexpr int requests = 256, waves = 64, rows = 32;
    // Fixed model/inputs, 64 waves of 256 requests; includes submission, result
    // collection/parity and joins, excludes startup. No network capacity claim.
    InferenceWorkerPool pool(model(), 4, requests, rows);
    auto expected = model().forward_fused(input(rows));
    pool.start();
    auto begin = InferenceWorkerPool::Clock::now();
    for (int wave = 0; wave < waves; ++wave) {
        std::vector<RequestHandle> handles;
        for (int i = 0; i < requests; ++i) handles.push_back(pool.submit(input(rows)));
        for (auto& handle : handles) {
            auto result = handle.result.get();
            require(result.status == RequestStatus::completed, "benchmark completion");
            parity(result.output, expected);
        }
    }
    pool.shutdown();
    double seconds = std::chrono::duration<double>(InferenceWorkerPool::Clock::now() - begin).count();
    auto s = pool.stats();
    std::cout << "{\"requests\":" << requests * waves << ",\"rows_per_request\":" << rows
              << ",\"workers\":4,\"queue_capacity\":256,\"model_dims\":[16,32,4],\"wall_seconds\":" << seconds
              << ",\"items_per_second\":" << requests * waves * rows / seconds
              << ",\"completed\":" << s.completed << ",\"peak_active\":" << s.peak_active
              << ",\"peak_queued\":" << s.peak_queued << ",\"arena_heap_reallocations\":" << s.arena_heap_reallocations
              << ",\"max_absolute_parity_tolerance\":0.000001,\"simd_backend\":\"" << simd_backend_name() << "\"}\n";
}
}
int main(int argc, char**) {
    try {
        if (argc > 1) { benchmark(); return 0; }
        test_validation(); test_bounded_admission_and_lifecycle(); test_cancellation_and_deadlines();
        test_shutdown_resolves_pending(); test_failure_isolation(); test_parallel_producers_and_arena_isolation();
        test_live_cancellation_and_shutdown();
        std::cout << "[PASS] Worker pool: 7 suites, including 4 producers / 200 parity-checked requests\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << '\n'; return 1;
    }
}
