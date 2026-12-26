#pragma once

#include "ml_inference/profiler.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ml_inference {

struct Tensor {
    std::size_t rows{0};
    std::size_t cols{0};
    std::vector<float> data;

    Tensor() = default;
    Tensor(std::size_t r, std::size_t c, float init_val = 0.0f)
        : rows(r), cols(c), data(r * c, init_val) {}

    inline float& at(std::size_t r, std::size_t c) {
        return data[r * cols + c];
    }

    inline float at(std::size_t r, std::size_t c) const {
        return data[r * cols + c];
    }

    inline std::size_t size() const {
        return data.size();
    }
};

class ActivationArena {
public:
    explicit ActivationArena(std::size_t capacity_floats = 262144)
        : buffer_(capacity_floats, 0.0f),
          offset_(0),
          peak_used_(0),
          reset_count_(0),
          allocation_calls_(0),
          heap_reallocations_(0) {}

    void reset() noexcept {
        offset_ = 0;
        ++reset_count_;
    }

    float* allocate(std::size_t count) {
        if (offset_ + count > buffer_.size()) {
            throw std::runtime_error("ActivationArena capacity exceeded");
        }
        float* ptr = buffer_.data() + offset_;
        offset_ += count;
        if (offset_ > peak_used_) {
            peak_used_ = offset_;
        }
        ++allocation_calls_;
        return ptr;
    }

    std::size_t used_floats() const noexcept { return offset_; }
    std::size_t peak_used_floats() const noexcept { return peak_used_; }
    std::size_t capacity_floats() const noexcept { return buffer_.size(); }
    std::size_t reset_count() const noexcept { return reset_count_; }
    std::size_t allocation_calls() const noexcept { return allocation_calls_; }
    std::size_t heap_reallocations() const noexcept { return heap_reallocations_; }

private:
    std::vector<float> buffer_;
    std::size_t offset_;
    std::size_t peak_used_;
    std::size_t reset_count_;
    std::size_t allocation_calls_;
    std::size_t heap_reallocations_;
};

enum class ActivationType : uint32_t {
    NONE = 0,
    RELU = 1,
    GELU = 2
};

struct LinearLayer {
    std::size_t in_features{0};
    std::size_t out_features{0};
    bool has_layer_norm{false};
    ActivationType activation{ActivationType::NONE};
    // Weight matrix stored row-major as [out_features, in_features] for unit-stride dot products
    std::vector<float> weights;
    std::vector<float> bias;
    std::vector<float> ln_gamma;
    std::vector<float> ln_beta;
};

struct GraphNode {
    std::string name;
    std::string op_type;  // "MatMul", "Add", "LayerNorm", "Relu", "Gelu", "Softmax"
    std::size_t in_features{0};
    std::size_t out_features{0};
    std::vector<float> weights;
    std::vector<float> bias;
    std::vector<float> gamma;
    std::vector<float> beta;
};

struct ComputationGraph {
    std::vector<GraphNode> nodes;
    uint32_t checksum{0};
};

struct FusionStats {
    std::size_t input_nodes{0};
    std::size_t fused_layers{0};
    std::size_t eliminated_intermediate_tensors{0};
    std::size_t fused_bias_ops{0};
    std::size_t fused_layernorm_ops{0};
    std::size_t fused_activation_ops{0};
    bool has_terminal_softmax{false};
};

class InferenceEngine {
public:
    InferenceEngine() = default;

    static InferenceEngine load_from_binary(const std::string& path);

    // Ahead-of-Time (AOT) graph pattern fusion pass: merges sequential
    // MatMul -> Add -> [LayerNorm] -> [Relu|Gelu] nodes into cache-resident LinearLayers
    static InferenceEngine compile_from_graph(const ComputationGraph& graph, FusionStats* stats = nullptr);

    void add_layer(LinearLayer layer);

    // Unfused baseline execution (separate matmul, bias, norm, activation passes)
    Tensor forward_unfused(const Tensor& input, OperatorProfiler* profiler = nullptr) const;

    // Fused execution (single cache-resident pass per layer using pre-allocated buffers)
    Tensor forward_fused(const Tensor& input, OperatorProfiler* profiler = nullptr) const;
    void forward_fused_into(const Tensor& input, Tensor& output, ActivationArena& arena, OperatorProfiler* profiler = nullptr) const;

    // Static ONNX JSON graph importer & shape inference validator against loaded layers
    void verify_onnx_json_topology(const std::string& onnx_json_path) const;

    std::size_t num_layers() const noexcept { return layers_.size(); }
    std::size_t input_dim() const noexcept { return layers_.empty() ? 0 : layers_.front().in_features; }
    std::size_t output_dim() const noexcept { return layers_.empty() ? 0 : layers_.back().out_features; }
    uint32_t model_checksum() const noexcept { return checksum_; }

private:
    std::vector<LinearLayer> layers_;
    uint32_t checksum_{0};
};

// Standalone operator primitives exposed for unit testing
const char* simd_backend_name() noexcept;

void op_matmul_bias_scalar(
    const float* input,
    std::size_t batch_size,
    std::size_t in_features,
    const float* weights_out_major,
    const float* bias,
    std::size_t out_features,
    float* output
);

void op_matmul_bias(
    const float* input,
    std::size_t batch_size,
    std::size_t in_features,
    const float* weights_out_major,
    const float* bias,
    std::size_t out_features,
    float* output
);

void op_layer_norm_inplace(
    float* data,
    std::size_t batch_size,
    std::size_t features,
    const float* gamma,
    const float* beta,
    float eps = 1e-5f
);

void op_relu_inplace(float* data, std::size_t count);
void op_gelu_inplace(float* data, std::size_t count);
void op_softmax_inplace(float* data, std::size_t batch_size, std::size_t classes);

struct BatchRequest {
    uint64_t request_id{0};
    uint64_t arrival_time_us{0};
    std::vector<float> features;
};

struct BatchResponse {
    uint64_t request_id{0};
    bool shed_due_to_deadline{false};
    uint64_t queue_wait_us{0};
    std::vector<float> probabilities;
};

struct BatchExecutionSummary {
    std::size_t requests_submitted{0};
    std::size_t requests_completed{0};
    std::size_t requests_shed{0};
    std::size_t batches_executed{0};
    double mean_batch_size{0.0};
    std::size_t arena_heap_reallocations{0};
};

class DynamicBatcher {
public:
    DynamicBatcher(
        const InferenceEngine& engine,
        std::size_t max_batch_size = 16,
        uint64_t max_queue_delay_us = 2000,
        std::size_t arena_capacity_floats = 262144
    );

    void enqueue(BatchRequest request);

    // Coalesce pending requests under max_batch_size and max_queue_delay_us at current_time_us,
    // shed expired requests, and execute fused batch inference on the worker arena.
    std::vector<BatchResponse> flush_due(uint64_t current_time_us, bool force_all = false);

    BatchExecutionSummary summary() const noexcept;

private:
    const InferenceEngine& engine_;
    std::size_t max_batch_size_;
    uint64_t max_queue_delay_us_;
    ActivationArena arena_;
    std::vector<BatchRequest> queue_;
    std::size_t requests_submitted_{0};
    std::size_t requests_completed_{0};
    std::size_t requests_shed_{0};
    std::size_t batches_executed_{0};
};

// Thread-safe model registry supporting atomic zero-downtime model hot-reloads
class ModelRegistry {
public:
    void register_model(const std::string& name, std::shared_ptr<const InferenceEngine> engine);
    std::shared_ptr<const InferenceEngine> get_model(const std::string& name) const;
    std::vector<std::string> list_models() const;

private:
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<const InferenceEngine>> models_;
};

enum class WorkerStatus : uint8_t {
    OK = 0,
    OVERLOAD_SHED = 1,
    DEADLINE_EXCEEDED = 2,
    INVALID_INPUT = 3,
    MODEL_NOT_FOUND = 4
};

struct WorkerResult {
    WorkerStatus status{WorkerStatus::OK};
    std::vector<float> probabilities;
    std::size_t predicted_class{0};
    double latency_us{0.0};
    std::string error_message;
};

struct WorkerPoolMetrics {
    uint64_t requests_submitted{0};
    uint64_t requests_completed{0};
    uint64_t requests_shed_overload{0};
    uint64_t requests_shed_deadline{0};
    std::size_t num_workers{0};
    std::size_t max_queue_depth{0};
    std::size_t current_queue_depth{0};
    uint64_t total_arena_heap_reallocations{0};
};

// Multi-model bounded serving pool backed by ModelRegistry with per-worker ActivationArenas,
// deadline cancellation, and queue-depth / estimated-delay admission control.
class ModelServingPool {
public:
    ModelServingPool(
        std::shared_ptr<ModelRegistry> registry,
        std::size_t num_workers = 4,
        std::size_t max_queue_depth = 64,
        std::size_t per_worker_arena_floats = 262144
    );
    ~ModelServingPool();

    ModelServingPool(const ModelServingPool&) = delete;
    ModelServingPool& operator=(const ModelServingPool&) = delete;

    WorkerResult submit_sync(
        const std::string& model_name,
        const std::vector<float>& features,
        uint64_t timeout_us = 50000,
        std::size_t batch_rows = 1
    );

    std::future<WorkerResult> submit_async(
        const std::string& model_name,
        std::vector<float> features,
        uint64_t timeout_us = 50000,
        std::size_t batch_rows = 1
    );

    WorkerPoolMetrics metrics() const noexcept;
    void shutdown();

private:
    struct PendingTask {
        std::shared_ptr<const InferenceEngine> engine;
        std::vector<float> features;
        std::size_t batch_rows{1};
        std::chrono::steady_clock::time_point submitted_at;
        std::chrono::steady_clock::time_point deadline;
        std::promise<WorkerResult> promise;
    };

    void worker_loop(std::size_t worker_idx);

    std::shared_ptr<ModelRegistry> registry_;
    std::size_t num_workers_;
    std::size_t max_queue_depth_;
    std::size_t per_worker_arena_floats_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<PendingTask> queue_;
    bool stopping_{false};
    double ema_exec_us_{50.0};

    std::vector<std::thread> workers_;
    std::atomic<uint64_t> requests_submitted_{0};
    std::atomic<uint64_t> requests_completed_{0};
    std::atomic<uint64_t> requests_shed_overload_{0};
    std::atomic<uint64_t> requests_shed_deadline_{0};
    std::atomic<uint64_t> total_arena_heap_reallocations_{0};
};

}  // namespace ml_inference
