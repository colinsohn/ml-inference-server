#pragma once

#include "ml_inference/engine.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>

namespace ml_inference {

enum class RequestStatus { completed, cancelled, deadline_exceeded, overloaded, stopped, failed };

struct InferenceResult {
    RequestStatus status{RequestStatus::failed};
    Tensor output;
    std::string error;
};

struct RequestHandle {
    std::future<InferenceResult> result;
    // Best effort: cannot retract a result that has already been published.
    void cancel() const noexcept { if (cancelled) cancelled->store(true); }
    std::shared_ptr<std::atomic<bool>> cancelled;
};

struct WorkerPoolStats {
    std::size_t accepted{0}, completed{0}, cancelled{0}, expired{0}, failed{0};
    std::size_t rejected{0}, queued{0}, active{0}, peak_queued{0}, peak_active{0};
    std::size_t arena_heap_reallocations{0};
};

// Owns an immutable copy of the model. Queueing is allowed before explicit start()
// for deterministic warmup/admission. shutdown() cancels queued work and joins
// running workers. It is terminal and safe to repeat. No detached threads.
class InferenceWorkerPool {
public:
    using Clock = std::chrono::steady_clock;
    InferenceWorkerPool(InferenceEngine engine, std::size_t workers,
                        std::size_t queue_capacity, std::size_t max_batch_size = 64,
                        std::size_t arena_capacity_floats = 262144);
    ~InferenceWorkerPool();
    InferenceWorkerPool(const InferenceWorkerPool&) = delete;
    InferenceWorkerPool& operator=(const InferenceWorkerPool&) = delete;

    void start();
    RequestHandle submit(Tensor input, Clock::time_point deadline = Clock::time_point::max());
    void shutdown();
    WorkerPoolStats stats() const;

private:
    struct Task {
        Tensor input;
        Clock::time_point deadline;
        std::shared_ptr<std::atomic<bool>> cancelled;
        std::promise<InferenceResult> promise;
    };
    void run(std::size_t index);
    const InferenceEngine engine_;
    const std::size_t queue_capacity_, max_batch_size_;
    std::vector<std::unique_ptr<ActivationArena>> arenas_;
    std::vector<std::thread> threads_;
    std::deque<Task> queue_;
    mutable std::mutex mutex_;
    std::mutex lifecycle_mutex_;
    std::condition_variable ready_;
    bool started_{false}, stopping_{false};
    WorkerPoolStats stats_;
};
}  // namespace ml_inference
