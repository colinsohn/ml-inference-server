#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ml_inference {

// One sequence per instance, projected Q/K/V supplied by the caller. Not shared
// across threads. Layout for one token is [head, head_dim], then tokens in cache.
class CausalAttentionKVCache {
public:
    CausalAttentionKVCache(std::size_t heads, std::size_t head_dim, std::size_t max_tokens)
        : heads_(heads), head_dim_(head_dim), max_tokens_(max_tokens),
          width_(checked_product(heads, head_dim)),
          elements_(checked_product(width_, max_tokens)),
          storage_bytes_(checked_sum(checked_product(checked_product(elements_, 2), sizeof(float)),
                                     checked_product(max_tokens, sizeof(double)))),
          keys_(elements_), values_(elements_), scores_(max_tokens),
          scale_(1.0 / std::sqrt(static_cast<double>(head_dim))) {}

    CausalAttentionKVCache(const CausalAttentionKVCache&) = delete;
    CausalAttentionKVCache& operator=(const CausalAttentionKVCache&) = delete;
    CausalAttentionKVCache(CausalAttentionKVCache&&) = delete;
    CausalAttentionKVCache& operator=(CausalAttentionKVCache&&) = delete;

    // Fixed-shape output must be allocated by the caller. Validation completes
    // before cache/output mutation. Successful decode performs no heap allocation.
    void decode(const std::vector<float>& query, const std::vector<float>& key,
                const std::vector<float>& value, std::vector<float>& output) {
        if (query.size() != width_ || key.size() != width_ || value.size() != width_ || output.size() != width_)
            throw std::invalid_argument("attention token/output width mismatch");
        if (tokens_ == max_tokens_)
            throw std::length_error("attention KV cache is full; reset or use a larger cache");
        for (std::size_t i = 0; i < width_; ++i) {
            if (!std::isfinite(query[i]) || !std::isfinite(key[i]) || !std::isfinite(value[i]))
                throw std::invalid_argument("attention Q/K/V must be finite");
        }
        std::copy(key.begin(), key.end(), keys_.begin() + tokens_ * width_);
        std::copy(value.begin(), value.end(), values_.begin() + tokens_ * width_);
        const std::size_t length = tokens_ + 1;
        for (std::size_t h = 0; h < heads_; ++h) {
            const std::size_t base = h * head_dim_;
            double maximum = -std::numeric_limits<double>::infinity();
            for (std::size_t t = 0; t < length; ++t) {
                double dot = 0.0;
                for (std::size_t d = 0; d < head_dim_; ++d)
                    dot += static_cast<double>(query[base + d]) * keys_[t * width_ + base + d];
                scores_[t] = dot * scale_;
                maximum = std::max(maximum, scores_[t]);
            }
            double denominator = 0.0;
            for (std::size_t t = 0; t < length; ++t) {
                scores_[t] = std::exp(scores_[t] - maximum);
                denominator += scores_[t];
            }
            for (std::size_t d = 0; d < head_dim_; ++d) {
                double numerator = 0.0;
                for (std::size_t t = 0; t < length; ++t)
                    numerator += scores_[t] * values_[t * width_ + base + d];
                output[base + d] = static_cast<float>(numerator / denominator);
            }
        }
        tokens_ = length;
    }

    // Logical sequence reset; this is not a secure memory erase.
    void reset() noexcept { tokens_ = 0; }
    std::size_t token_count() const noexcept { return tokens_; }
    std::size_t token_width() const noexcept { return width_; }
    std::size_t capacity_tokens() const noexcept { return max_tokens_; }
    // Requested vector element storage only, excludes allocator/object overhead.
    std::size_t storage_bytes() const noexcept { return storage_bytes_; }

private:
    static std::size_t checked_product(std::size_t a, std::size_t b) {
        if (!a || !b) throw std::invalid_argument("attention dimensions must be positive");
        if (a > std::numeric_limits<std::size_t>::max() / b)
            throw std::length_error("attention cache size overflow");
        return a * b;
    }
    static std::size_t checked_sum(std::size_t a, std::size_t b) {
        if (a > std::numeric_limits<std::size_t>::max() - b)
            throw std::length_error("attention storage size overflow");
        return a + b;
    }
    const std::size_t heads_, head_dim_, max_tokens_, width_, elements_, storage_bytes_;
    std::vector<float> keys_, values_;
    std::vector<double> scores_;
    const double scale_;
    std::size_t tokens_{0};
};

} // namespace ml_inference
