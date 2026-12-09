#include "inference_engine.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace mlis;
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
template<class F> void invalid(F action) {
    bool caught = false;
    try { action(); } catch (const std::invalid_argument&) { caught = true; }
    require(caught, "invalid numerical/storage input was accepted");
}
void tests() {
    LinearLayer zero(3, 2, std::vector<float>(6, 0), {0.5f, -0.5f});
    for (float s : zero.qscales) require(s == 1, "zero-channel scale");
    for (auto w : zero.qweights) require(w == 0, "zero-channel weight");
    require(max_abs_diff(zero.forward(Tensor(2, 3, 1), Precision::FP32),
                         zero.forward(Tensor(2, 3, 1), Precision::INT8)) == 0, "zero-channel parity");
    // Regress the old <=1e-12 collapse-to-zero behavior and reciprocal overflow.
    for (float magnitude : {1e-20f, 1e-13f, 0.1f, 1000.0f, std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::denorm_min()}) {
        LinearLayer layer(3, 1, {magnitude, -magnitude, magnitude * 0.25f}, {0});
        require(layer.qweights[0] > 0 && layer.qweights[1] < 0, "finite nonzero channel collapsed");
        require(std::isfinite(layer.qscales[0]) && layer.qscales[0] > 0, "finite positive scale");
        for (size_t i = 0; i < layer.weights.size(); ++i) {
            double error = std::abs(double(layer.weights[i]) - double(layer.qweights[i]) * layer.qscales[0]);
            double tolerance = double(layer.qscales[0]) * 0.501 + double(magnitude) * 1e-6;
            require(error <= tolerance, "half-step reconstruction bound");
        }
    }
    LinearLayer channels(3, 2, {1, -1, 0.5f, 0.001f, -0.001f, 0}, {0, 0});
    require(channels.qscales[0] > channels.qscales[1] * 999, "per-channel ranges were merged");
    Tensor x(1, 3, 0.5f);
    require(max_abs_diff(channels.forward(x, Precision::FP32), channels.forward(x, Precision::INT8)) < 0.003,
            "direct linear INT8 error");
    auto old_weights = channels.qweights;
    auto old_scales = channels.qscales;
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        channels.weights[0] = bad;
        invalid([&] { channels.quantize_per_channel(); });
        require(channels.qweights == old_weights && channels.qscales == old_scales, "partial cache mutation");
    }
    channels.weights[0] = 1;
    channels.bias[0] = std::numeric_limits<float>::infinity();
    invalid([&] { channels.quantize_per_channel(); });
    channels.bias[0] = 0;
    auto malformed = x; malformed.data.pop_back();
    invalid([&] { channels.forward(malformed, Precision::INT8); });
    channels.qscales[0] = 0;
    invalid([&] { channels.forward(x, Precision::INT8); });
    channels.quantize_per_channel();
    invalid([&] { channels.forward(x, static_cast<Precision>(7)); });
    channels.weights.pop_back();
    invalid([&] { channels.quantize_per_channel(); });
    invalid([&] { channels.forward(x, Precision::FP32); });
    std::cout << "[PASS] INT8 edge cases: zero/mixed/tiny/subnormal/large channels, error bounds, invalid caches/storage and finite checks\n";
}
Tensor samples(size_t count, uint64_t seed) {
    Tensor result(count, 16);
    for (float& v : result.data) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        v = static_cast<float>((seed >> 11) * (1.0 / 9007199254740992.0) * 2 - 1);
    }
    return result;
}
struct Errors { double mae, rmse, max, p95, top1; };
Errors errors(const SequentialModel& model, const Tensor& input) {
    auto fp = model.forward(input, Precision::FP32), q = model.forward(input, Precision::INT8);
    double sum = 0, squared = 0, max = 0;
    size_t agree = 0;
    std::vector<double> absolute;
    for (size_t r = 0; r < fp.rows; ++r) {
        double fp_sum = 0, q_sum = 0;
        for (size_t c = 0; c < fp.cols; ++c) {
            size_t i = r * fp.cols + c;
            require(std::isfinite(fp.data[i]) && std::isfinite(q.data[i]) && q.data[i] >= 0 && q.data[i] <= 1,
                    "invalid probability output");
            double d = std::abs(double(fp.data[i]) - q.data[i]);
            sum += d; squared += d * d; max = std::max(max, d); absolute.push_back(d);
            fp_sum += fp.data[i]; q_sum += q.data[i];
        }
        require(std::abs(fp_sum - 1) < 1e-5 && std::abs(q_sum - 1) < 1e-5, "softmax conservation");
        auto fbegin = fp.data.begin() + r * fp.cols, qbegin = q.data.begin() + r * q.cols;
        agree += std::max_element(fbegin, fbegin + fp.cols) - fbegin ==
                 std::max_element(qbegin, qbegin + q.cols) - qbegin;
    }
    std::sort(absolute.begin(), absolute.end());
    return {sum / fp.size(), std::sqrt(squared / fp.size()), max,
            absolute[static_cast<size_t>(std::ceil(0.95 * absolute.size())) - 1], double(agree) / fp.rows};
}
void print_errors(const Errors& e) {
    std::cout << "{\"mae\":" << e.mae << ",\"rmse\":" << e.rmse << ",\"max_absolute_error\":" << e.max
              << ",\"p95_absolute_error\":" << e.p95 << ",\"top1_agreement\":" << e.top1 << "}";
}
void audit() {
    const auto model = SequentialModel::create_deterministic_mlp({16, 64, 32, 4}, Activation::GELU, true, true, 20261208);
    const auto calibration = errors(model, samples(128, 9001));
    const auto evaluation = errors(model, samples(1000, 9002));
    // Frozen smoke thresholds; no scales or parameters are fitted to either split.
    require(evaluation.max < 0.02 && evaluation.top1 >= 0.95, "fixed quantization smoke threshold failed");
    std::cout << std::setprecision(10) << "{\"format_version\":1,\"model_seed\":20261208,\"model_dims\":[16,64,32,4],"
              << "\"method\":\"symmetric per-output-channel INT8 weights; FP32 activations/bias/accumulation\","
              << "\"calibration\":{\"samples\":128,\"seed\":9001,\"errors\":";
    print_errors(calibration);
    std::cout << "},\"evaluation\":{\"samples\":1000,\"seed\":9002,\"errors\":";
    print_errors(evaluation);
    std::cout << "},\"fp32_weight_bytes\":" << model.fp32_weight_bytes()
              << ",\"int8_weights_plus_scales_bytes\":" << model.int8_weight_bytes()
              << ",\"latencies\":[";
    bool comma = false;
    double checksum = 0;
    for (size_t batch : {size_t(1), size_t(32)}) {
        auto input = samples(batch, 9003);
        std::vector<double> fp_times, q_times;
        for (int warm = 0; warm < 20; ++warm) {
            checksum += model.forward(input, Precision::FP32).data[0];
            checksum += model.forward(input, Precision::INT8).data[0];
        }
        // Alternate ordering to reduce systematic warm-cache/order bias.
        for (int iteration = 0; iteration < 200; ++iteration) {
            for (int order = 0; order < 2; ++order) {
                bool quantized = (iteration + order) % 2;
                auto begin = std::chrono::steady_clock::now();
                auto out = model.forward(input, quantized ? Precision::INT8 : Precision::FP32);
                auto end = std::chrono::steady_clock::now();
                checksum += out.data[0];
                (quantized ? q_times : fp_times).push_back(std::chrono::duration<double, std::micro>(end - begin).count());
            }
        }
        auto print_latency = [&](const char* precision, std::vector<double>& t) {
            std::sort(t.begin(), t.end());
            if (comma) std::cout << ',';
            comma = true;
            std::cout << "{\"batch\":" << batch << ",\"precision\":\"" << precision
                      << "\",\"iterations\":200,\"p50_us\":" << t[99] << ",\"p95_us\":" << t[189]
                      << ",\"p99_us\":" << t[197] << '}';
        };
        print_latency("FP32", fp_times); print_latency("INT8", q_times);
    }
    std::cout << "],\"checksum\":" << checksum
              << ",\"scope\":\"synthetic untrained C++20 model; calibration split only measures FP32/INT8 differences; weight scales use weights alone; no activation quantization, task accuracy, cross-runtime parity or production serving claim; FP32 and INT8 caches coexist in memory\"}\n";
}
}
int main(int argc, char**) {
    try { if (argc > 1) audit(); else tests(); return 0; }
    catch (const std::exception& e) { std::cerr << "[FAIL] " << e.what() << '\n'; return 1; }
}
