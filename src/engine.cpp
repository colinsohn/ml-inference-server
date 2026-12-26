#include "ml_inference/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ml_inference {

namespace {

constexpr uint32_t kMagicHeader = 0x53494C4D;  // "MLIS" in little-endian
constexpr uint32_t kFormatVersion = 1;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

inline float gelu_scalar(float x) noexcept {
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
}

uint32_t fnv1a_hash_bytes(const void* ptr, std::size_t num_bytes, uint32_t seed = 2166136261u) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(ptr);
    uint32_t h = seed;
    for (std::size_t i = 0; i < num_bytes; ++i) {
        h ^= static_cast<uint32_t>(bytes[i]);
        h *= 16777619u;
    }
    return h;
}

}  // namespace

const char* simd_backend_name() noexcept {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    return "ARM_NEON";
#elif defined(__AVX2__)
    return "X86_AVX2";
#else
    return "SCALAR_4X_UNROLLED";
#endif
}

void op_matmul_bias_scalar(
    const float* input,
    std::size_t batch_size,
    std::size_t in_features,
    const float* weights_out_major,
    const float* bias,
    std::size_t out_features,
    float* output
) {
    for (std::size_t b = 0; b < batch_size; ++b) {
        const float* x_row = input + b * in_features;
        float* y_row = output + b * out_features;

        for (std::size_t o = 0; o < out_features; ++o) {
            const float* w_row = weights_out_major + o * in_features;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;

            std::size_t k = 0;
            const std::size_t k_unroll = (in_features / 4) * 4;
            for (; k < k_unroll; k += 4) {
                acc0 += x_row[k + 0] * w_row[k + 0];
                acc1 += x_row[k + 1] * w_row[k + 1];
                acc2 += x_row[k + 2] * w_row[k + 2];
                acc3 += x_row[k + 3] * w_row[k + 3];
            }
            float sum = (acc0 + acc1) + (acc2 + acc3);
            for (; k < in_features; ++k) {
                sum += x_row[k] * w_row[k];
            }
            y_row[o] = sum + (bias ? bias[o] : 0.0f);
        }
    }
}

void op_matmul_bias(
    const float* input,
    std::size_t batch_size,
    std::size_t in_features,
    const float* weights_out_major,
    const float* bias,
    std::size_t out_features,
    float* output
) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    for (std::size_t b = 0; b < batch_size; ++b) {
        const float* x_row = input + b * in_features;
        float* y_row = output + b * out_features;

        for (std::size_t o = 0; o < out_features; ++o) {
            const float* w_row = weights_out_major + o * in_features;
            float32x4_t vsum = vdupq_n_f32(0.0f);
            std::size_t k = 0;
            const std::size_t k_vec = (in_features / 4) * 4;
            for (; k < k_vec; k += 4) {
                float32x4_t vx = vld1q_f32(x_row + k);
                float32x4_t vw = vld1q_f32(w_row + k);
                vsum = vfmaq_f32(vsum, vx, vw);
            }
            float lane[4];
            vst1q_f32(lane, vsum);
            float sum = (lane[0] + lane[1]) + (lane[2] + lane[3]);
            for (; k < in_features; ++k) {
                sum += x_row[k] * w_row[k];
            }
            y_row[o] = sum + (bias ? bias[o] : 0.0f);
        }
    }
#elif defined(__AVX2__)
    for (std::size_t b = 0; b < batch_size; ++b) {
        const float* x_row = input + b * in_features;
        float* y_row = output + b * out_features;

        for (std::size_t o = 0; o < out_features; ++o) {
            const float* w_row = weights_out_major + o * in_features;
            __m256 vsum = _mm256_setzero_ps();
            std::size_t k = 0;
            const std::size_t k_vec = (in_features / 8) * 8;
            for (; k < k_vec; k += 8) {
                __m256 vx = _mm256_loadu_ps(x_row + k);
                __m256 vw = _mm256_loadu_ps(w_row + k);
                vsum = _mm256_add_ps(vsum, _mm256_mul_ps(vx, vw));
            }
            alignas(32) float lane[8];
            _mm256_storeu_ps(lane, vsum);
            float sum = ((lane[0] + lane[1]) + (lane[2] + lane[3])) +
                        ((lane[4] + lane[5]) + (lane[6] + lane[7]));
            for (; k < in_features; ++k) {
                sum += x_row[k] * w_row[k];
            }
            y_row[o] = sum + (bias ? bias[o] : 0.0f);
        }
    }
#else
    op_matmul_bias_scalar(input, batch_size, in_features, weights_out_major, bias, out_features, output);
#endif
}

void op_layer_norm_inplace(
    float* data,
    std::size_t batch_size,
    std::size_t features,
    const float* gamma,
    const float* beta,
    float eps
) {
    if (features == 0) {
        return;
    }
    const float inv_n = 1.0f / static_cast<float>(features);
    for (std::size_t b = 0; b < batch_size; ++b) {
        float* row = data + b * features;
        float sum = 0.0f;
        for (std::size_t j = 0; j < features; ++j) {
            sum += row[j];
        }
        const float mean = sum * inv_n;

        float var_sum = 0.0f;
        for (std::size_t j = 0; j < features; ++j) {
            const float d = row[j] - mean;
            var_sum += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(var_sum * inv_n + eps);

        for (std::size_t j = 0; j < features; ++j) {
            const float norm = (row[j] - mean) * inv_std;
            const float g = gamma ? gamma[j] : 1.0f;
            const float bt = beta ? beta[j] : 0.0f;
            row[j] = norm * g + bt;
        }
    }
}

void op_relu_inplace(float* data, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        data[i] = data[i] > 0.0f ? data[i] : 0.0f;
    }
}

void op_gelu_inplace(float* data, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        data[i] = gelu_scalar(data[i]);
    }
}

void op_softmax_inplace(float* data, std::size_t batch_size, std::size_t classes) {
    if (classes == 0) {
        return;
    }
    for (std::size_t b = 0; b < batch_size; ++b) {
        float* row = data + b * classes;
        float max_val = row[0];
        for (std::size_t c = 1; c < classes; ++c) {
            if (row[c] > max_val) {
                max_val = row[c];
            }
        }
        float sum_exp = 0.0f;
        for (std::size_t c = 0; c < classes; ++c) {
            row[c] = std::exp(row[c] - max_val);
            sum_exp += row[c];
        }
        const float inv_sum = 1.0f / sum_exp;
        for (std::size_t c = 0; c < classes; ++c) {
            row[c] *= inv_sum;
        }
    }
}

void InferenceEngine::add_layer(LinearLayer layer) {
    if (layer.weights.size() != layer.in_features * layer.out_features) {
        throw std::invalid_argument("LinearLayer weight dimension mismatch");
    }
    if (layer.bias.size() != layer.out_features) {
        throw std::invalid_argument("LinearLayer bias dimension mismatch");
    }
    if (layer.has_layer_norm) {
        if (layer.ln_gamma.size() != layer.out_features || layer.ln_beta.size() != layer.out_features) {
            throw std::invalid_argument("LinearLayer LayerNorm parameter mismatch");
        }
    }
    if (!layers_.empty() && layers_.back().out_features != layer.in_features) {
        throw std::invalid_argument("Adjacent layer feature dimension mismatch");
    }
    layers_.push_back(std::move(layer));
}

InferenceEngine InferenceEngine::load_from_binary(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open binary model file: " + path);
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t num_layers = 0;
    uint32_t expected_checksum = 0;

    in.read(reinterpret_cast<char*>(&magic), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&num_layers), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&expected_checksum), sizeof(uint32_t));

    if (!in || magic != kMagicHeader) {
        throw std::runtime_error("Invalid model binary header magic");
    }
    if (version != kFormatVersion) {
        throw std::runtime_error("Unsupported model binary version");
    }
    if (num_layers == 0 || num_layers > 256) {
        throw std::runtime_error("Invalid number of layers in model binary");
    }

    InferenceEngine engine;
    uint32_t rolling_hash = 2166136261u;

    for (uint32_t i = 0; i < num_layers; ++i) {
        uint32_t in_f = 0;
        uint32_t out_f = 0;
        uint32_t has_ln = 0;
        uint32_t act_code = 0;

        in.read(reinterpret_cast<char*>(&in_f), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&out_f), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&has_ln), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&act_code), sizeof(uint32_t));

        LinearLayer layer;
        layer.in_features = in_f;
        layer.out_features = out_f;
        layer.has_layer_norm = (has_ln != 0);
        layer.activation = static_cast<ActivationType>(act_code);

        layer.weights.resize(static_cast<std::size_t>(in_f) * out_f);
        layer.bias.resize(out_f);
        in.read(reinterpret_cast<char*>(layer.weights.data()), layer.weights.size() * sizeof(float));
        in.read(reinterpret_cast<char*>(layer.bias.data()), layer.bias.size() * sizeof(float));

        rolling_hash = fnv1a_hash_bytes(layer.weights.data(), layer.weights.size() * sizeof(float), rolling_hash);
        rolling_hash = fnv1a_hash_bytes(layer.bias.data(), layer.bias.size() * sizeof(float), rolling_hash);

        if (layer.has_layer_norm) {
            layer.ln_gamma.resize(out_f);
            layer.ln_beta.resize(out_f);
            in.read(reinterpret_cast<char*>(layer.ln_gamma.data()), layer.ln_gamma.size() * sizeof(float));
            in.read(reinterpret_cast<char*>(layer.ln_beta.data()), layer.ln_beta.size() * sizeof(float));
            rolling_hash = fnv1a_hash_bytes(layer.ln_gamma.data(), layer.ln_gamma.size() * sizeof(float), rolling_hash);
            rolling_hash = fnv1a_hash_bytes(layer.ln_beta.data(), layer.ln_beta.size() * sizeof(float), rolling_hash);
        }

        if (!in) {
            throw std::runtime_error("Unexpected EOF while reading model binary layer " + std::to_string(i));
        }
        engine.add_layer(std::move(layer));
    }

    if (expected_checksum != 0 && rolling_hash != expected_checksum) {
        throw std::runtime_error("Model weight checksum verification failed");
    }
    engine.checksum_ = rolling_hash;
    return engine;
}

Tensor InferenceEngine::forward_unfused(const Tensor& input, OperatorProfiler* profiler) const {
    if (layers_.empty()) {
        throw std::runtime_error("InferenceEngine has no layers");
    }
    if (input.cols != input_dim()) {
        throw std::invalid_argument("Input tensor column dimension mismatch");
    }

    Tensor current = input;
    for (std::size_t idx = 0; idx < layers_.size(); ++idx) {
        const auto& layer = layers_[idx];
        Tensor next(current.rows, layer.out_features);
        {
            OperatorProfiler::Scope scope(profiler, ProfileOp::MatMul, idx);
            // Step 1: Pure MatMul without bias
            op_matmul_bias(
                current.data.data(),
                current.rows,
                layer.in_features,
                layer.weights.data(),
                nullptr,
                layer.out_features,
                next.data.data()
            );
        }
        {
            OperatorProfiler::Scope scope(profiler, ProfileOp::Bias, idx);
            // Step 2: Separate bias addition pass
            for (std::size_t r = 0; r < next.rows; ++r) {
                for (std::size_t c = 0; c < next.cols; ++c) {
                    next.at(r, c) += layer.bias[c];
                }
            }
        }
        // Step 3: LayerNorm if enabled
        if (layer.has_layer_norm) {
            OperatorProfiler::Scope scope(profiler, ProfileOp::LayerNorm, idx);
            op_layer_norm_inplace(
                next.data.data(),
                next.rows,
                next.cols,
                layer.ln_gamma.data(),
                layer.ln_beta.data()
            );
        }
        // Step 4: Activation pass
        if (layer.activation == ActivationType::RELU) {
            OperatorProfiler::Scope scope(profiler, ProfileOp::Relu, idx);
            op_relu_inplace(next.data.data(), next.size());
        } else if (layer.activation == ActivationType::GELU) {
            OperatorProfiler::Scope scope(profiler, ProfileOp::Gelu, idx);
            op_gelu_inplace(next.data.data(), next.size());
        }
        current = std::move(next);
    }

    {
        OperatorProfiler::Scope scope(profiler, ProfileOp::Softmax, layers_.size());
        op_softmax_inplace(current.data.data(), current.rows, current.cols);
    }
    return current;
}

void InferenceEngine::forward_fused_into(
    const Tensor& input,
    Tensor& output,
    ActivationArena& arena,
    OperatorProfiler* profiler
) const {
    if (layers_.empty()) {
        throw std::runtime_error("InferenceEngine has no layers");
    }
    if (input.cols != input_dim()) {
        throw std::invalid_argument("Input tensor column dimension mismatch");
    }

    arena.reset();
    const std::size_t batch_size = input.rows;
    const float* cur_ptr = input.data.data();
    std::size_t cur_cols = input.cols;

    for (std::size_t idx = 0; idx < layers_.size(); ++idx) {
        const auto& layer = layers_[idx];
        const bool is_last = (idx + 1 == layers_.size());
        float* out_ptr = nullptr;
        if (is_last) {
            if (output.rows != batch_size || output.cols != layer.out_features) {
                output = Tensor(batch_size, layer.out_features);
            }
            out_ptr = output.data.data();
        } else {
            out_ptr = arena.allocate(batch_size * layer.out_features);
        }

        {
            OperatorProfiler::Scope scope(profiler, ProfileOp::FusedLinear, idx);
            // Fused MatMul + Bias directly into pre-allocated arena buffer (zero heap allocations)
            op_matmul_bias(
                cur_ptr,
                batch_size,
                cur_cols,
                layer.weights.data(),
                layer.bias.data(),
                layer.out_features,
                out_ptr
            );

            // Cache-resident row-local LayerNorm + Activation before row leaves L1 cache
            for (std::size_t b = 0; b < batch_size; ++b) {
                float* y_row = out_ptr + b * layer.out_features;
                if (layer.has_layer_norm) {
                    op_layer_norm_inplace(
                        y_row,
                        1,
                        layer.out_features,
                        layer.ln_gamma.data(),
                        layer.ln_beta.data()
                    );
                }
                if (layer.activation == ActivationType::RELU) {
                    op_relu_inplace(y_row, layer.out_features);
                } else if (layer.activation == ActivationType::GELU) {
                    op_gelu_inplace(y_row, layer.out_features);
                }
            }
        }
        cur_ptr = out_ptr;
        cur_cols = layer.out_features;
    }

    {
        OperatorProfiler::Scope scope(profiler, ProfileOp::Softmax, layers_.size());
        op_softmax_inplace(output.data.data(), batch_size, output.cols);
    }
}

Tensor InferenceEngine::forward_fused(const Tensor& input, OperatorProfiler* profiler) const {
    ActivationArena arena(std::max<std::size_t>(65536, input.rows * 1024));
    Tensor output(input.rows, output_dim());
    forward_fused_into(input, output, arena, profiler);
    return output;
}

void InferenceEngine::verify_onnx_json_topology(const std::string& onnx_json_path) const {
    if (layers_.empty()) {
        throw std::runtime_error("Cannot verify ONNX topology on empty InferenceEngine");
    }
    std::ifstream in(onnx_json_path);
    if (!in) {
        throw std::runtime_error("Failed to open ONNX JSON topology file: " + onnx_json_path);
    }
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (content.find("\"op_type\": \"Softmax\"") == std::string::npos) {
        throw std::runtime_error("ONNX topology missing terminal Softmax node");
    }

    std::size_t search_pos = 0;
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const auto& layer = layers_[i];
        const std::string in_tag = "\"in_features\": " + std::to_string(layer.in_features);
        const std::string out_tag = "\"out_features\": " + std::to_string(layer.out_features);
        const std::size_t p_in = content.find(in_tag, search_pos);
        if (p_in == std::string::npos) {
            throw std::runtime_error(
                "ONNX static shape inference failed at layer " + std::to_string(i) +
                ": expected " + in_tag
            );
        }
        const std::size_t p_out = content.find(out_tag, p_in);
        if (p_out == std::string::npos) {
            throw std::runtime_error(
                "ONNX static shape inference failed at layer " + std::to_string(i) +
                ": expected " + out_tag
            );
        }
        search_pos = p_out + out_tag.size();
    }

    if (checksum_ != 0) {
        const std::string chk_tag = "\"model_checksum_fnv1a\": " + std::to_string(checksum_);
        if (content.find(chk_tag) == std::string::npos) {
            throw std::runtime_error("ONNX topology checksum mismatch against binary weights");
        }
    }
}

InferenceEngine InferenceEngine::compile_from_graph(const ComputationGraph& graph, FusionStats* stats) {
    if (graph.nodes.empty()) {
        throw std::invalid_argument("Cannot compile empty ComputationGraph");
    }

    FusionStats local_stats{};
    local_stats.input_nodes = graph.nodes.size();

    InferenceEngine engine;
    std::size_t idx = 0;
    const std::size_t n = graph.nodes.size();

    while (idx < n) {
        const auto& node = graph.nodes[idx];
        if (node.op_type == "Softmax") {
            if (idx + 1 != n) {
                throw std::invalid_argument("Softmax node must be the terminal node in ComputationGraph");
            }
            if (engine.layers_.empty()) {
                throw std::invalid_argument("Softmax cannot appear before any MatMul layer");
            }
            local_stats.has_terminal_softmax = true;
            ++idx;
            break;
        }

        if (node.op_type != "MatMul") {
            throw std::invalid_argument("Expected MatMul head for fused linear block, got: " + node.op_type);
        }

        LinearLayer fused;
        fused.in_features = node.in_features;
        fused.out_features = node.out_features;
        fused.weights = node.weights;
        fused.bias.assign(node.out_features, 0.0f);
        ++idx;

        // Optional pattern match: Add (bias)
        if (idx < n && graph.nodes[idx].op_type == "Add") {
            const auto& add_node = graph.nodes[idx];
            if (add_node.bias.size() != fused.out_features) {
                throw std::invalid_argument("Fused Add node bias dimension mismatch");
            }
            fused.bias = add_node.bias;
            ++local_stats.fused_bias_ops;
            ++local_stats.eliminated_intermediate_tensors;
            ++idx;
        }

        // Optional pattern match: LayerNorm
        if (idx < n && graph.nodes[idx].op_type == "LayerNorm") {
            const auto& ln_node = graph.nodes[idx];
            if (ln_node.gamma.size() != fused.out_features || ln_node.beta.size() != fused.out_features) {
                throw std::invalid_argument("Fused LayerNorm parameter dimension mismatch");
            }
            fused.has_layer_norm = true;
            fused.ln_gamma = ln_node.gamma;
            fused.ln_beta = ln_node.beta;
            ++local_stats.fused_layernorm_ops;
            ++local_stats.eliminated_intermediate_tensors;
            ++idx;
        }

        // Optional pattern match: Relu or Gelu
        if (idx < n && (graph.nodes[idx].op_type == "Relu" || graph.nodes[idx].op_type == "Gelu")) {
            const auto& act_node = graph.nodes[idx];
            fused.activation = (act_node.op_type == "Relu") ? ActivationType::RELU : ActivationType::GELU;
            ++local_stats.fused_activation_ops;
            ++local_stats.eliminated_intermediate_tensors;
            ++idx;
        }

        engine.add_layer(std::move(fused));
        ++local_stats.fused_layers;
    }

    if (!local_stats.has_terminal_softmax) {
        throw std::invalid_argument("ComputationGraph missing terminal Softmax node");
    }

    engine.checksum_ = graph.checksum;
    if (stats != nullptr) {
        *stats = local_stats;
    }
    return engine;
}

DynamicBatcher::DynamicBatcher(
    const InferenceEngine& engine,
    std::size_t max_batch_size,
    uint64_t max_queue_delay_us,
    std::size_t arena_capacity_floats
)
    : engine_(engine),
      max_batch_size_(max_batch_size),
      max_queue_delay_us_(max_queue_delay_us),
      arena_(arena_capacity_floats) {
    if (max_batch_size_ == 0) {
        throw std::invalid_argument("max_batch_size must be >= 1");
    }
}

void DynamicBatcher::enqueue(BatchRequest request) {
    if (request.features.size() != engine_.input_dim()) {
        throw std::invalid_argument("BatchRequest feature vector dimension mismatch");
    }
    queue_.push_back(std::move(request));
    ++requests_submitted_;
}

std::vector<BatchResponse> DynamicBatcher::flush_due(uint64_t current_time_us, bool force_all) {
    std::vector<BatchResponse> responses;
    if (queue_.empty()) {
        return responses;
    }

    // Check if queue trigger condition is met: either full batch, oldest request reached deadline, or force_all
    const uint64_t oldest_arrival = queue_.front().arrival_time_us;
    const bool deadline_reached = (current_time_us >= oldest_arrival) &&
                                  ((current_time_us - oldest_arrival) >= max_queue_delay_us_);
    if (!force_all && queue_.size() < max_batch_size_ && !deadline_reached) {
        return responses;
    }

    std::size_t cursor = 0;
    const std::size_t in_dim = engine_.input_dim();
    const std::size_t out_dim = engine_.output_dim();

    while (cursor < queue_.size()) {
        std::vector<const BatchRequest*> active_batch;
        active_batch.reserve(max_batch_size_);

        while (cursor < queue_.size() && active_batch.size() < max_batch_size_) {
            const auto& req = queue_[cursor];
            ++cursor;
            const uint64_t wait_us = (current_time_us >= req.arrival_time_us)
                                         ? (current_time_us - req.arrival_time_us)
                                         : 0;
            if (wait_us > max_queue_delay_us_) {
                BatchResponse shed_resp;
                shed_resp.request_id = req.request_id;
                shed_resp.shed_due_to_deadline = true;
                shed_resp.queue_wait_us = wait_us;
                responses.push_back(std::move(shed_resp));
                ++requests_shed_;
                continue;
            }
            active_batch.push_back(&req);
        }

        if (active_batch.empty()) {
            continue;
        }

        Tensor batch_in(active_batch.size(), in_dim);
        for (std::size_t r = 0; r < active_batch.size(); ++r) {
            std::memcpy(
                batch_in.data.data() + r * in_dim,
                active_batch[r]->features.data(),
                in_dim * sizeof(float)
            );
        }

        Tensor batch_out(active_batch.size(), out_dim);
        engine_.forward_fused_into(batch_in, batch_out, arena_);
        ++batches_executed_;

        for (std::size_t r = 0; r < active_batch.size(); ++r) {
            const auto* req = active_batch[r];
            BatchResponse resp;
            resp.request_id = req->request_id;
            resp.shed_due_to_deadline = false;
            resp.queue_wait_us = (current_time_us >= req->arrival_time_us)
                                     ? (current_time_us - req->arrival_time_us)
                                     : 0;
            resp.probabilities.assign(
                batch_out.data.begin() + static_cast<std::ptrdiff_t>(r * out_dim),
                batch_out.data.begin() + static_cast<std::ptrdiff_t>((r + 1) * out_dim)
            );
            responses.push_back(std::move(resp));
            ++requests_completed_;
        }

        if (!force_all && (queue_.size() - cursor) < max_batch_size_) {
            break;
        }
    }

    queue_.erase(queue_.begin(), queue_.begin() + static_cast<std::ptrdiff_t>(cursor));
    return responses;
}

BatchExecutionSummary DynamicBatcher::summary() const noexcept {
    BatchExecutionSummary s{};
    s.requests_submitted = requests_submitted_;
    s.requests_completed = requests_completed_;
    s.requests_shed = requests_shed_;
    s.batches_executed = batches_executed_;
    s.mean_batch_size = batches_executed_ > 0
                            ? static_cast<double>(requests_completed_) / static_cast<double>(batches_executed_)
                            : 0.0;
    s.arena_heap_reallocations = arena_.heap_reallocations();
    return s;
}

void ModelRegistry::register_model(
    const std::string& name,
    std::shared_ptr<const InferenceEngine> engine
) {
    if (name.empty() || !engine) {
        throw std::invalid_argument("Model name must be non-empty and engine must be non-null");
    }
    std::lock_guard<std::mutex> lock(mu_);
    models_[name] = std::move(engine);
}

std::shared_ptr<const InferenceEngine> ModelRegistry::get_model(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = models_.find(name);
    return it == models_.end() ? nullptr : it->second;
}

std::vector<std::string> ModelRegistry::list_models() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::string> names;
    names.reserve(models_.size());
    for (const auto& kv : models_) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

ModelServingPool::ModelServingPool(
    std::shared_ptr<ModelRegistry> registry,
    std::size_t num_workers,
    std::size_t max_queue_depth,
    std::size_t per_worker_arena_floats
)
    : registry_(std::move(registry)),
      num_workers_(std::max<std::size_t>(1, num_workers)),
      max_queue_depth_(max_queue_depth),
      per_worker_arena_floats_(per_worker_arena_floats) {
    if (!registry_) {
        throw std::invalid_argument("ModelServingPool requires a non-null ModelRegistry");
    }
    workers_.reserve(num_workers_);
    for (std::size_t i = 0; i < num_workers_; ++i) {
        workers_.emplace_back(&ModelServingPool::worker_loop, this, i);
    }
}

ModelServingPool::~ModelServingPool() {
    shutdown();
}

void ModelServingPool::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopping_) {
            return;
        }
        stopping_ = true;
        while (!queue_.empty()) {
            PendingTask task = std::move(queue_.front());
            queue_.pop_front();
            WorkerResult res;
            res.status = WorkerStatus::OVERLOAD_SHED;
            res.error_message = "Worker pool shutting down";
            task.promise.set_value(std::move(res));
        }
    }
    cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();
}

std::future<WorkerResult> ModelServingPool::submit_async(
    const std::string& model_name,
    std::vector<float> features,
    uint64_t timeout_us,
    std::size_t batch_rows
) {
    requests_submitted_.fetch_add(1, std::memory_order_relaxed);
    std::promise<WorkerResult> prom;
    std::future<WorkerResult> fut = prom.get_future();

    auto engine = registry_->get_model(model_name);
    if (!engine) {
        WorkerResult res;
        res.status = WorkerStatus::MODEL_NOT_FOUND;
        res.error_message = "Model not found: " + model_name;
        prom.set_value(std::move(res));
        return fut;
    }

    if (batch_rows == 0 || batch_rows > 16 || features.size() % batch_rows != 0 ||
        features.size() / batch_rows != engine->input_dim() ||
        std::any_of(features.begin(), features.end(), [](float v) { return !std::isfinite(v); })) {
        WorkerResult res;
        res.status = WorkerStatus::INVALID_INPUT;
        res.error_message = "Expected " + std::to_string(engine->input_dim()) +
                            " features, got " + std::to_string(features.size());
        prom.set_value(std::move(res));
        return fut;
    }

    if (timeout_us == 0) {
        requests_shed_deadline_.fetch_add(1, std::memory_order_relaxed);
        WorkerResult res;
        res.status = WorkerStatus::DEADLINE_EXCEEDED;
        res.error_message = "Request deadline budget is 0 us";
        prom.set_value(std::move(res));
        return fut;
    }

    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (stopping_ || queue_.size() >= max_queue_depth_) {
            requests_shed_overload_.fetch_add(1, std::memory_order_relaxed);
            WorkerResult res;
            res.status = WorkerStatus::OVERLOAD_SHED;
            res.error_message = "Admission control shed request: queue depth limit reached";
            prom.set_value(std::move(res));
            return fut;
        }
        // Estimate wait delay based on queued items per worker and moving average execution time
        const double est_wait_us =
            (static_cast<double>(queue_.size()) / static_cast<double>(num_workers_)) * ema_exec_us_;
        if (queue_.size() > 0 && est_wait_us > static_cast<double>(timeout_us)) {
            requests_shed_overload_.fetch_add(1, std::memory_order_relaxed);
            WorkerResult res;
            res.status = WorkerStatus::OVERLOAD_SHED;
            res.error_message = "Admission control shed request: estimated queue wait exceeds timeout budget";
            prom.set_value(std::move(res));
            return fut;
        }

        PendingTask task;
        task.engine = std::move(engine);
        task.features = std::move(features);
        task.batch_rows = batch_rows;
        task.submitted_at = now;
        task.deadline = now + std::chrono::microseconds(timeout_us);
        task.promise = std::move(prom);
        queue_.push_back(std::move(task));
    }
    cv_.notify_one();
    return fut;
}

WorkerResult ModelServingPool::submit_sync(
    const std::string& model_name,
    const std::vector<float>& features,
    uint64_t timeout_us,
    std::size_t batch_rows
) {
    return submit_async(model_name, features, timeout_us, batch_rows).get();
}

void ModelServingPool::worker_loop(std::size_t /*worker_idx*/) {
    ActivationArena arena(per_worker_arena_floats_);
    while (true) {
        PendingTask task;
        {
            std::unique_lock<std::mutex> lock(mu_);
            cv_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
            if (stopping_ && queue_.empty()) {
                break;
            }
            task = std::move(queue_.front());
            queue_.pop_front();
        }

        const auto start = std::chrono::steady_clock::now();
        if (start > task.deadline) {
            requests_shed_deadline_.fetch_add(1, std::memory_order_relaxed);
            WorkerResult res;
            res.status = WorkerStatus::DEADLINE_EXCEEDED;
            res.error_message = "Request cancelled: expired in queue before execution";
            res.latency_us = std::chrono::duration<double, std::micro>(start - task.submitted_at).count();
            task.promise.set_value(std::move(res));
            continue;
        }

        WorkerResult res;
        try {
            Tensor input(task.batch_rows, task.engine->input_dim());
            std::memcpy(input.data.data(), task.features.data(), task.features.size() * sizeof(float));
            Tensor output(task.batch_rows, task.engine->output_dim());
            const std::size_t reallocs_before = arena.heap_reallocations();
            task.engine->forward_fused_into(input, output, arena);
            const std::size_t reallocs_after = arena.heap_reallocations();
            if (reallocs_after > reallocs_before) {
                total_arena_heap_reallocations_.fetch_add(
                    static_cast<uint64_t>(reallocs_after - reallocs_before),
                    std::memory_order_relaxed
                );
            }

            const auto end = std::chrono::steady_clock::now();
            const double exec_us = std::chrono::duration<double, std::micro>(end - start).count();
            {
                std::lock_guard<std::mutex> lock(mu_);
                ema_exec_us_ = 0.85 * ema_exec_us_ + 0.15 * exec_us;
            }

            res.status = WorkerStatus::OK;
            res.probabilities = std::move(output.data);
            std::size_t best_cls = 0;
            for (std::size_t i = 1; i < task.engine->output_dim(); ++i) {
                if (res.probabilities[i] > res.probabilities[best_cls]) {
                    best_cls = i;
                }
            }
            res.predicted_class = best_cls;
            res.latency_us = std::chrono::duration<double, std::micro>(end - task.submitted_at).count();
            requests_completed_.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::exception& ex) {
            res.status = WorkerStatus::INVALID_INPUT;
            res.error_message = ex.what();
        }
        task.promise.set_value(std::move(res));
    }
}

WorkerPoolMetrics ModelServingPool::metrics() const noexcept {
    WorkerPoolMetrics m{};
    m.requests_submitted = requests_submitted_.load(std::memory_order_relaxed);
    m.requests_completed = requests_completed_.load(std::memory_order_relaxed);
    m.requests_shed_overload = requests_shed_overload_.load(std::memory_order_relaxed);
    m.requests_shed_deadline = requests_shed_deadline_.load(std::memory_order_relaxed);
    m.num_workers = num_workers_;
    m.max_queue_depth = max_queue_depth_;
    m.total_arena_heap_reallocations = total_arena_heap_reallocations_.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(mu_);
        m.current_queue_depth = queue_.size();
    }
    return m;
}

}  // namespace ml_inference
