#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

namespace ml_inference {

enum class ProfileOp { MatMul, Bias, LayerNorm, Relu, Gelu, FusedLinear, Softmax };
inline const char* profile_op_name(ProfileOp op) noexcept {
    switch (op) {
    case ProfileOp::MatMul: return "MatMul";
    case ProfileOp::Bias: return "Bias";
    case ProfileOp::LayerNorm: return "LayerNorm";
    case ProfileOp::Relu: return "Relu";
    case ProfileOp::Gelu: return "Gelu";
    case ProfileOp::FusedLinear: return "FusedLinear";
    case ProfileOp::Softmax: return "Softmax";
    }
    return "Unknown";
}

struct ProfileEvent {
    ProfileOp op{};
    std::size_t layer{};
    std::int64_t start_ns{};
    std::int64_t duration_ns{};
    bool completed{};
};

// One caller-owned recorder per execution thread. Not thread safe: never share
// a recorder between concurrent calls. Construction/export allocate; recording
// writes a fixed-size buffer and counts dropped events without growing it.
class OperatorProfiler {
public:
    using Clock = std::chrono::steady_clock;
    explicit OperatorProfiler(std::size_t capacity = 4096)
        : events_(capacity), epoch_(Clock::now()) {}
    void reset() noexcept { size_ = dropped_ = 0; epoch_ = Clock::now(); }
    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept { return events_.size(); }
    std::size_t dropped() const noexcept { return dropped_; }
    const ProfileEvent* data() const noexcept { return events_.data(); }

    class Scope {
    public:
        Scope(OperatorProfiler* owner, ProfileOp op, std::size_t layer) noexcept
            : owner_(owner), op_(op), layer_(layer),
              start_(owner ? Clock::now() : Clock::time_point{}),
              exceptions_(owner ? std::uncaught_exceptions() : 0) {}
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        ~Scope() noexcept {
            if (!owner_) return;
            const auto end = Clock::now();
            if (owner_->size_ == owner_->events_.size()) { ++owner_->dropped_; return; }
            owner_->events_[owner_->size_++] = {op_, layer_,
                std::chrono::duration_cast<std::chrono::nanoseconds>(start_ - owner_->epoch_).count(),
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count(),
                std::uncaught_exceptions() == exceptions_};
        }
    private:
        OperatorProfiler* owner_;
        ProfileOp op_;
        std::size_t layer_;
        Clock::time_point start_;
        int exceptions_;
    };

    // Chrome complete events use microseconds (including fractional ns).
    // Fixed names/numeric arguments avoid user text and JSON escaping concerns.
    // Lane is supplied by the caller when displaying separately owned traces.
    std::string chrome_trace(std::uint32_t lane = 0) const {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::fixed << std::setprecision(3)
            << "{\"displayTimeUnit\":\"ns\",\"dropped_events\":" << dropped_
            << ",\"traceEvents\":[";
        for (std::size_t i = 0; i < size_; ++i) {
            const auto& e = events_[i];
            if (i) out << ',';
            out << "{\"name\":\"" << profile_op_name(e.op)
                << "\",\"cat\":\"inference\",\"ph\":\"X\",\"pid\":1,\"tid\":" << lane
                << ",\"ts\":" << e.start_ns / 1000.0 << ",\"dur\":" << e.duration_ns / 1000.0
                << ",\"args\":{\"layer\":" << e.layer << ",\"completed\":"
                << (e.completed ? "true" : "false") << "}}";
        }
        out << "]}";
        return out.str();
    }
private:
    std::vector<ProfileEvent> events_;
    std::size_t size_{0};
    std::size_t dropped_{0};
    Clock::time_point epoch_;
};

} // namespace ml_inference
