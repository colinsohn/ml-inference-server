// Test bridge for the existing C++20 FP32 and INT8 paths, not a serving endpoint.
#include "inference_engine.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void tensor_json(std::ostream& out, const mlis::Tensor& tensor) {
    out << '[';
    for (size_t r = 0; r < tensor.rows; ++r) {
        if (r) out << ',';
        out << '[';
        for (size_t c = 0; c < tensor.cols; ++c) {
            if (c) out << ',';
            out << tensor.at(r, c);
        }
        out << ']';
    }
    out << ']';
}
}
int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("expected model, input and output paths");
        auto model = mlis::SequentialModel::load(argv[1]);
        std::ifstream input(argv[2], std::ios::binary);
        uint32_t rows = 0, cols = 0;
        input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        input.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        if (!input || !rows || rows > 4096 || cols != model.input_dim() || !cols || cols > 4096)
            throw std::runtime_error("invalid probe input shape");
        mlis::Tensor data(rows, cols);
        input.read(reinterpret_cast<char*>(data.data.data()), data.size() * sizeof(float));
        if (!input || input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("truncated or trailing input bytes");
        auto fp = model.forward(data, mlis::Precision::FP32);
        auto q = model.forward(data, mlis::Precision::INT8);
        std::ofstream out(argv[3]);
        out << std::setprecision(std::numeric_limits<float>::max_digits10);
        out << "{\"rows\":" << rows << ",\"cols\":" << model.output_dim() << ",\"fp32\":";
        tensor_json(out, fp);
        out << ",\"int8\":"; tensor_json(out, q);
        out << ",\"quantized_layers\":[";
        bool comma = false;
        for (const auto& layer : model.layers()) {
            if (comma) out << ',';
            comma = true;
            out << "{\"weights\":[";
            for (size_t i = 0; i < layer.qweights.size(); ++i) {
                if (i) out << ',';
                out << static_cast<int>(layer.qweights[i]);
            }
            out << "],\"scales\":[";
            for (size_t i = 0; i < layer.qscales.size(); ++i) {
                if (i) out << ',';
                out << layer.qscales[i];
            }
            out << "]}";
        }
        out << "]}\n";
        out.close();
        if (!out) throw std::runtime_error("could not write probe result");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "cross-runtime probe failed: " << error.what() << '\n';
        return 1;
    }
}
