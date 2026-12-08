#include "ml_inference/worker_pool.hpp"
#include <algorithm>
#include <limits>
#include <utility>

namespace ml_inference {

InferenceWorkerPool::InferenceWorkerPool(InferenceEngine engine, std::size_t workers,
                                         std::size_t queue_capacity, std::size_t max_batch_size,
                                         std::size_t arena_capacity_floats)
    : engine_(std::move(engine)), queue_capacity_(queue_capacity), max_batch_size_(max_batch_size) {
    if (!workers || !queue_capacity || !max_batch_size || !arena_capacity_floats || !engine_.num_layers()) {
        throw std::invalid_argument("worker count, queue, batch, arena and model must be nonempty");
    }
    arenas_.reserve(workers);
    threads_.reserve(workers);
    for (std::size_t i = 0; i < workers; ++i) {
        arenas_.push_back(std::make_unique<ActivationArena>(arena_capacity_floats));
    }
}

InferenceWorkerPool::~InferenceWorkerPool() { shutdown(); }

void InferenceWorkerPool::start() {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_) throw std::logic_error("cannot restart a stopped worker pool");
        if (started_) return;
        started_ = true;
    }
    try {
        for (std::size_t i = 0; i < arenas_.size(); ++i) {
            threads_.emplace_back(&InferenceWorkerPool::run, this, i);
        }
    } catch (...) {
        // A partial launch must not leave joinable threads on constructor/caller failure.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            for (auto& task : queue_) {
                task.promise.set_value({RequestStatus::cancelled, {}, {}});
                ++stats_.cancelled;
            }
            queue_.clear();
        }
        ready_.notify_all();
        for (auto& thread : threads_) thread.join();
        throw;
    }
}

RequestHandle InferenceWorkerPool::submit(Tensor input, Clock::time_point deadline) {
    if (!input.rows || input.rows > max_batch_size_ || input.cols != engine_.input_dim() ||
        !input.cols || input.rows > std::numeric_limits<std::size_t>::max() / input.cols ||
        input.data.size() != input.rows * input.cols) {
        throw std::invalid_argument("invalid input tensor shape, storage or batch bound");
    }
    Task task{std::move(input), deadline, std::make_shared<std::atomic<bool>>(false), {}};
    RequestHandle handle{task.promise.get_future(), task.cancelled};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_ || queue_.size() >= queue_capacity_) {
            ++stats_.rejected;
            task.promise.set_value({stopping_ ? RequestStatus::stopped : RequestStatus::overloaded, {}, {}});
            return handle;
        }
        queue_.push_back(std::move(task));
        ++stats_.accepted;
        stats_.peak_queued = std::max(stats_.peak_queued, queue_.size());
    }
    ready_.notify_one();
    return handle;
}

void InferenceWorkerPool::run(std::size_t index) {
    auto& arena = *arenas_[index];
    for (;;) {
        Task task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
            if (stopping_) return;
            task = std::move(queue_.front());
            queue_.pop_front();
            ++stats_.active;
            stats_.peak_active = std::max(stats_.peak_active, stats_.active);
        }
        InferenceResult result;
        try {
            if (task.cancelled->load()) result.status = RequestStatus::cancelled;
            else if (Clock::now() >= task.deadline) result.status = RequestStatus::deadline_exceeded;
            else {
                engine_.forward_fused_into(task.input, result.output, arena);
                // Kernels are not preemptible. Suppress results if cancellation or
                // expiry is observed after execution, before publishing the future.
                if (task.cancelled->load()) result.status = RequestStatus::cancelled;
                else if (Clock::now() >= task.deadline) result.status = RequestStatus::deadline_exceeded;
                else result.status = RequestStatus::completed;
            }
        } catch (const std::exception& error) {
            result.status = RequestStatus::failed;
            result.error = error.what();
        } catch (...) {
            result.status = RequestStatus::failed;
            result.error = "unknown inference failure";
        }
        if (result.status != RequestStatus::completed) result.output = Tensor{};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            --stats_.active;
            switch (result.status) {
                case RequestStatus::completed: ++stats_.completed; break;
                case RequestStatus::cancelled: ++stats_.cancelled; break;
                case RequestStatus::deadline_exceeded: ++stats_.expired; break;
                default: ++stats_.failed; break;
            }
            // Each worker owns its arena; read it only on that worker and publish
            // the aggregate under the stats lock. Arenas never grow after startup.
            stats_.arena_heap_reallocations += arena.heap_reallocations();
        }
        task.promise.set_value(std::move(result));
    }
}

void InferenceWorkerPool::shutdown() {
    std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
    std::deque<Task> abandoned;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        abandoned.swap(queue_);
        stats_.cancelled += abandoned.size();
    }
    for (auto& task : abandoned) task.promise.set_value({RequestStatus::cancelled, {}, {}});
    ready_.notify_all();
    for (auto& thread : threads_) if (thread.joinable()) thread.join();
}

WorkerPoolStats InferenceWorkerPool::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto snapshot = stats_;
    snapshot.queued = queue_.size();
    return snapshot;
}
}  // namespace ml_inference
