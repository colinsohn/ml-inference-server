#include "ml_inference/http_server.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstring>
#include <iomanip>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace ml_inference {

namespace {

bool parse_predict_payload(
    const std::string& body,
    std::vector<float>& features_out,
    uint64_t& timeout_us_out,
    std::string& error_out
) {
    features_out.clear();
    timeout_us_out = 50000;  // 50 ms default SLA timeout budget

    // Locate "features" key
    const std::size_t key_pos = body.find("\"features\"");
    if (key_pos == std::string::npos) {
        error_out = "Missing required JSON field 'features'";
        return false;
    }
    const std::size_t colon_pos = body.find(':', key_pos + 10);
    if (colon_pos == std::string::npos) {
        error_out = "Malformed JSON near 'features'";
        return false;
    }
    const std::size_t open_bracket = body.find('[', colon_pos + 1);
    if (open_bracket == std::string::npos) {
        error_out = "'features' must be a JSON array of numbers";
        return false;
    }
    const std::size_t close_bracket = body.find(']', open_bracket + 1);
    if (close_bracket == std::string::npos) {
        error_out = "Unterminated 'features' JSON array";
        return false;
    }

    const std::string array_slice = body.substr(open_bracket + 1, close_bracket - open_bracket - 1);
    std::size_t i = 0;
    while (i < array_slice.size()) {
        while (i < array_slice.size() && (std::isspace(static_cast<unsigned char>(array_slice[i])) || array_slice[i] == ',')) {
            ++i;
        }
        if (i >= array_slice.size()) {
            break;
        }
        const char* start_ptr = array_slice.c_str() + i;
        char* end_ptr = nullptr;
        errno = 0;
        const float val = std::strtof(start_ptr, &end_ptr);
        if (end_ptr == start_ptr || errno == ERANGE || !std::isfinite(val)) {
            error_out = "Invalid numeric element inside 'features' array";
            return false;
        }
        features_out.push_back(val);
        i = static_cast<std::size_t>(end_ptr - array_slice.c_str());
        while (i < array_slice.size() && std::isspace(static_cast<unsigned char>(array_slice[i]))) {
            ++i;
        }
        if (i < array_slice.size() && array_slice[i] != ',') {
            error_out = "Expected comma separator in 'features' array";
            return false;
        }
    }

    if (features_out.empty()) {
        error_out = "'features' array must not be empty";
        return false;
    }

    // Bound numeric conversion before casting to the worker deadline budget.
    const auto timeout_key = body.find("\"timeout_ms\"");
    if (timeout_key != std::string::npos) {
        const auto colon = body.find(':', timeout_key + 12);
        if (colon == std::string::npos) { error_out = "Missing timeout value"; return false; }
        const char* value = body.c_str() + colon + 1;
        char* end = nullptr;
        errno = 0;
        const double ms = std::strtod(value, &end);
        if (end == value || errno == ERANGE || !std::isfinite(ms) || ms < 0 || ms > 60000) {
            error_out = "timeout_ms must be finite in [0,60000]"; return false;
        }
        while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end != ',' && *end != '}') { error_out = "Invalid timeout delimiter"; return false; }
        timeout_us_out = static_cast<uint64_t>(ms * 1000.0);
    }

    return true;
}

bool send_all(int fd, const std::string& data) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        if (static_cast<unsigned char>(c) >= 0x20) {
            out.push_back(c);
        }
    }
    return out;
}

}  // namespace

HttpInferenceServer::HttpInferenceServer(
    std::shared_ptr<ModelRegistry> registry,
    std::shared_ptr<ModelServingPool> pool,
    uint16_t port
)
    : registry_(std::move(registry)),
      pool_(std::move(pool)),
      requested_port_(port) {
    if (!registry_ || !pool_) {
        throw std::invalid_argument("HttpInferenceServer requires non-null registry and worker pool");
    }
}

HttpInferenceServer::~HttpInferenceServer() {
    stop();
}

uint16_t HttpInferenceServer::start_listening() {
    std::signal(SIGPIPE, SIG_IGN);

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        throw std::runtime_error("Failed to create TCP socket");
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // Strictly 127.0.0.1 loopback only
    addr.sin_port = htons(requested_port_);

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("Failed to bind loopback socket on 127.0.0.1");
    }

    if (::listen(listen_fd_, 64) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("Failed to listen on loopback socket");
    }

    sockaddr_in bound{};
    socklen_t len = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
        bound_port_ = ntohs(bound.sin_port);
    }
    return bound_port_;
}

void HttpInferenceServer::stop() {
    stop_requested_.store(true, std::memory_order_release);
}

void HttpInferenceServer::serve_forever() {
    if (listen_fd_ < 0) {
        start_listening();
    }
    while (!stop_requested_.load(std::memory_order_acquire)) {
        pollfd pfd{};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int ready = ::poll(&pfd, 1, 50);
        if (ready < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (ready == 0) {
            continue;
        }
        sockaddr_in client_addr{};
        socklen_t client_len = sizeof(client_addr);
        const int client_fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_len);
        if (client_fd < 0) {
            if (errno == EINTR && !stop_requested_.load(std::memory_order_acquire)) {
                continue;
            }
            break;
        }
        handle_client(client_fd);
        ::close(client_fd);
    }
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

std::string HttpInferenceServer::build_http_response(
    int status_code,
    const std::string& reason,
    const std::string& content_type,
    const std::string& body
) const {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << reason << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "\r\n"
        << body;
    return oss.str();
}

void HttpInferenceServer::handle_client(int client_fd) {
    struct timeval tv{};
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    std::size_t header_end = std::string::npos;
    std::size_t content_length = 0;

    while (true) {
        const ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        raw.append(buf, static_cast<std::size_t>(n));
        if (raw.size() > kMaxRequestBodyBytes + 8192) {
            send_all(
                client_fd,
                build_http_response(413, "Payload Too Large", "application/json", "{\"error\":\"Request exceeds 64 KiB cap\"}\n")
            );
            return;
        }
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string headers_lower = raw.substr(0, header_end);
                for (char& c : headers_lower) {
                    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                }
                const std::size_t cl_pos = headers_lower.find("content-length:");
                if (cl_pos != std::string::npos) {
                    const std::size_t cl_end = headers_lower.find("\r\n", cl_pos);
                    const std::string cl_val = headers_lower.substr(
                        cl_pos + 15,
                        cl_end == std::string::npos ? std::string::npos : cl_end - (cl_pos + 15)
                    );
                    content_length = static_cast<std::size_t>(std::strtoull(cl_val.c_str(), nullptr, 10));
                    if (content_length > kMaxRequestBodyBytes) {
                        send_all(
                            client_fd,
                            build_http_response(413, "Payload Too Large", "application/json", "{\"error\":\"Content-Length exceeds 64 KiB cap\"}\n")
                        );
                        return;
                    }
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_length) {
            break;
        }
    }

    if (header_end == std::string::npos) {
        send_all(
            client_fd,
            build_http_response(400, "Bad Request", "application/json", "{\"error\":\"Incomplete HTTP headers\"}\n")
        );
        return;
    }

    const std::size_t req_line_end = raw.find("\r\n");
    std::istringstream req_line(raw.substr(0, req_line_end));
    std::string method;
    std::string path;
    req_line >> method >> path;
    const std::string body = raw.substr(header_end + 4, content_length);

    if (method == "GET" && path == "/healthz") {
        const auto models = registry_->list_models();
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"simd_backend\":\"" << simd_backend_name() << "\",\"models\":[";
        for (std::size_t i = 0; i < models.size(); ++i) {
            oss << "\"" << json_escape(models[i]) << "\"" << (i + 1 < models.size() ? "," : "");
        }
        oss << "]}\n";
        send_all(client_fd, build_http_response(200, "OK", "application/json", oss.str()));
        return;
    }

    if (method == "GET" && path == "/metrics") {
        const auto m = pool_->metrics();
        std::ostringstream oss;
        oss << "# TYPE ml_infer_requests_submitted_total counter\n"
            << "ml_infer_requests_submitted_total " << m.requests_submitted << "\n"
            << "# TYPE ml_infer_requests_completed_total counter\n"
            << "ml_infer_requests_completed_total " << m.requests_completed << "\n"
            << "# TYPE ml_infer_requests_shed_overload_total counter\n"
            << "ml_infer_requests_shed_overload_total " << m.requests_shed_overload << "\n"
            << "# TYPE ml_infer_requests_shed_deadline_total counter\n"
            << "ml_infer_requests_shed_deadline_total " << m.requests_shed_deadline << "\n"
            << "# TYPE ml_infer_arena_heap_reallocations_total counter\n"
            << "ml_infer_arena_heap_reallocations_total " << m.total_arena_heap_reallocations << "\n"
            << "# TYPE ml_infer_queue_depth gauge\n"
            << "ml_infer_queue_depth " << m.current_queue_depth << "\n";
        send_all(client_fd, build_http_response(200, "OK", "text/plain; version=0.0.4", oss.str()));
        return;
    }

    std::string route_path = path;
    std::size_t batch_rows = 1;
    const std::string batch_marker = ":predict-batch/";
    const auto batch_pos = path.rfind(batch_marker);
    if (method == "POST" && batch_pos != std::string::npos) {
        const auto count = path.substr(batch_pos + batch_marker.size());
        if (count.empty() || count.size() > 2 ||
            count.find_first_not_of("0123456789") != std::string::npos ||
            (batch_rows = static_cast<std::size_t>(std::stoul(count))) == 0 || batch_rows > 16) {
            send_all(client_fd, build_http_response(400, "Bad Request", "application/json", "{\"error\":\"batch rows must be 1..16\"}\n"));
            return;
        }
        route_path = path.substr(0, batch_pos) + ":predict";
    }
    const std::string prefix = "/v1/models/";
    const std::string suffix = ":predict";
    if (method == "POST" && route_path.size() > prefix.size() + suffix.size() &&
        route_path.compare(0, prefix.size(), prefix) == 0 &&
        route_path.compare(route_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
        const std::string model_name = route_path.substr(prefix.size(), route_path.size() - prefix.size() - suffix.size());

        std::vector<float> features;
        uint64_t timeout_us = 50000;
        std::string parse_err;
        if (!parse_predict_payload(body, features, timeout_us, parse_err)) {
            send_all(
                client_fd,
                build_http_response(400, "Bad Request", "application/json", "{\"error\":\"" + json_escape(parse_err) + "\"}\n")
            );
            return;
        }

        WorkerResult res = pool_->submit_sync(model_name, features, timeout_us, batch_rows);
        if (res.status == WorkerStatus::MODEL_NOT_FOUND) {
            send_all(
                client_fd,
                build_http_response(404, "Not Found", "application/json", "{\"error\":\"" + json_escape(res.error_message) + "\"}\n")
            );
            return;
        }
        if (res.status == WorkerStatus::INVALID_INPUT) {
            send_all(
                client_fd,
                build_http_response(400, "Bad Request", "application/json", "{\"error\":\"" + json_escape(res.error_message) + "\"}\n")
            );
            return;
        }
        if (res.status == WorkerStatus::OVERLOAD_SHED) {
            send_all(
                client_fd,
                build_http_response(503, "Service Unavailable", "application/json", "{\"error\":\"" + json_escape(res.error_message) + "\"}\n")
            );
            return;
        }
        if (res.status == WorkerStatus::DEADLINE_EXCEEDED) {
            send_all(
                client_fd,
                build_http_response(504, "Gateway Timeout", "application/json", "{\"error\":\"" + json_escape(res.error_message) + "\"}\n")
            );
            return;
        }

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(8);
        oss << "{\"model\":\"" << json_escape(model_name) << "\",\"predicted_class\":"
            << res.predicted_class << ",\"latency_us\":" << std::setprecision(3) << res.latency_us
            << ",\"probabilities\":[";
        oss << std::setprecision(8);
        for (std::size_t i = 0; i < res.probabilities.size(); ++i) {
            oss << res.probabilities[i] << (i + 1 < res.probabilities.size() ? "," : "");
        }
        oss << "],\"batch_rows\":" << batch_rows
            << ",\"output_dim\":" << res.probabilities.size() / batch_rows << "}\n";
        send_all(client_fd, build_http_response(200, "OK", "application/json", oss.str()));
        return;
    }

    send_all(
        client_fd,
        build_http_response(404, "Not Found", "application/json", "{\"error\":\"Unknown route\"}\n")
    );
}

}  // namespace ml_inference
