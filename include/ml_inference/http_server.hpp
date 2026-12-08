#pragma once

#include "ml_inference/engine.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace ml_inference {

// Loopback-only (127.0.0.1) HTTP/1.1 JSON inference server exposing:
//   GET  /healthz
//   GET  /metrics (Prometheus text format)
//   POST /v1/models/<name>:predict
class HttpInferenceServer {
public:
    static constexpr std::size_t kMaxRequestBodyBytes = 65536;

    HttpInferenceServer(
        std::shared_ptr<ModelRegistry> registry,
        std::shared_ptr<ModelServingPool> pool,
        uint16_t port = 0
    );
    ~HttpInferenceServer();

    HttpInferenceServer(const HttpInferenceServer&) = delete;
    HttpInferenceServer& operator=(const HttpInferenceServer&) = delete;

    // Bind to 127.0.0.1:<port> (port=0 assigns an ephemeral port) and start listening.
    uint16_t start_listening();

    // Serve incoming connections until stop() is called.
    void serve_forever();

    void stop();

    uint16_t bound_port() const noexcept { return bound_port_; }

private:
    void handle_client(int client_fd);
    std::string build_http_response(
        int status_code,
        const std::string& reason,
        const std::string& content_type,
        const std::string& body
    ) const;

    std::shared_ptr<ModelRegistry> registry_;
    std::shared_ptr<ModelServingPool> pool_;
    uint16_t requested_port_;
    uint16_t bound_port_{0};
    int listen_fd_{-1};
    std::atomic<bool> stop_requested_{false};
};

}  // namespace ml_inference
