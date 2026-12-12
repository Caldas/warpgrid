#pragma once
#include "win32_compat.hpp"
#include "auth.hpp"
#include "dashboard_html.hpp"
#include "json.hpp"
#include "telemetry.hpp"
#include "tokenizer.hpp"
#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include("version_stamp.hpp")
#include "version_stamp.hpp"
#endif
#endif

namespace ink {

inline const char* warpgrid_version() {
#ifdef WARPGRID_VERSION
    return WARPGRID_VERSION;
#else
    return "dev";
#endif
}

inline std::string format_health_json() {
    return std::string("{\"status\":\"ok\",\"version\":") + json::escape_str(warpgrid_version()) + "}";
}

struct RequestTelemetryInput {
    uint64_t req_id = 0;
    std::string request_id;
    int slot_id = -1;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    float temperature = 0.0f;
    std::chrono::steady_clock::time_point t_start{};
    uint64_t start_unix_ns = 0;
    int spec_steps = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    bool used_dflash2 = false;
    bool cancelled = false;
    std::string finish_reason;
    std::string error;
};

// Shared HTTP/SSE transport, authentication, CORS, observability routes, and
// socket lifecycle base class for OpenAIServer<ModelT> and DeepSeekOpenAIServer.
class HttpServerBase {
protected:
    std::string served_name_;
    int port_;
    std::string api_key_;
    bool dashboard_enabled_ = false;
    std::string dashboard_cors_origin_;
    std::atomic<uint64_t> next_req_id_{1};
    ServerMetrics metrics_;
    OtlpExporter otlp_;

public:
    HttpServerBase(std::string served_name, int port,
                   std::string otlp_endpoint, std::string api_key,
                   bool dashboard_enabled, std::string dashboard_cors_origin,
                   std::string backend_name, int max_slots, int max_seq_len,
                   bool dflash2_enabled)
        : served_name_(std::move(served_name)),
          port_(port),
          api_key_(std::move(api_key)),
          dashboard_enabled_(dashboard_enabled),
          dashboard_cors_origin_(std::move(dashboard_cors_origin)),
          metrics_(served_name_, std::move(backend_name), max_slots, max_seq_len,
                   dflash2_enabled, parse_http_url(otlp_endpoint).valid, warpgrid_version()),
          otlp_(otlp_endpoint) {}

    virtual ~HttpServerBase() = default;

    static bool send_all(socket_t fd, const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
#ifdef MSG_NOSIGNAL
            int flags = MSG_NOSIGNAL;
#else
            int flags = 0;
#endif
            ssize_t n = ::send(fd, data.data() + sent, static_cast<int>(data.size() - sent), flags);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    static const char* http_status_text(int status) {
        switch (status) {
            case 200: return "OK";
            case 204: return "No Content";
            case 400: return "Bad Request";
            case 401: return "Unauthorized";
            case 404: return "Not Found";
            default:  return "Error";
        }
    }

    static void send_text(socket_t fd, int status, const char* content_type, const std::string& body,
                          const std::string& extra_headers = "") {
        std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + http_status_text(status) +
                          "\r\nContent-Type: " + content_type + "\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n" + extra_headers +
                          "Connection: close\r\n\r\n";
        send_all(fd, hdr + body);
    }

    static void send_json(socket_t fd, int status, const std::string& body,
                          const std::string& extra_headers = "") {
        send_text(fd, status, "application/json", body, extra_headers);
    }

    static void send_unauthorized(socket_t fd, const std::string& extra_headers = "") {
        send_text(fd, 401, "application/json",
                  "{\"error\":{\"message\":\"Unauthorized: invalid or missing API key\","
                  "\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}",
                  "WWW-Authenticate: Bearer\r\n" + extra_headers);
    }

    static void close_fd(socket_t fd) {
        ink::win32::close_socket(fd);
    }

    static bool send_sse_headers(socket_t fd, const std::string& extra_headers = "") {
        std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Cache-Control: no-cache\r\nConnection: close\r\n" + extra_headers + "\r\n";
        return send_all(fd, hdr);
    }

    static std::string format_sse_delta_frame(const std::string& served_name,
                                              const std::string& field,
                                              const std::string& text) {
        std::string chunk_json = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
            + json::escape_str(served_name) + ",\"choices\":[{\"index\":0,\"delta\":{"
            + json::escape_str(field) + ":" + json::escape_str(text) + "},\"finish_reason\":null}]}";
        return "data: " + chunk_json + "\n\n";
    }

    static bool send_sse_delta(socket_t fd, const std::string& served_name,
                               const std::string& field, const std::string& text) {
        return send_all(fd, format_sse_delta_frame(served_name, field, text));
    }

    static bool send_sse_tool_call(socket_t fd, const std::string& served_name,
                                   const json::Value& tc, size_t index) {
        json::Value delta_tc = tc;
        delta_tc["index"] = json::Value{json::Value::Number, false, static_cast<double>(index)};
        std::string chunk_json = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
            + json::escape_str(served_name) + ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":["
            + json::dump(delta_tc) + "]},\"finish_reason\":null}]}";
        return send_all(fd, "data: " + chunk_json + "\n\n");
    }

    static bool send_sse_done(socket_t fd, const std::string& served_name,
                              const std::string& finish_reason,
                              int prompt_len, int completion_tokens, int cached_tokens,
                              const std::string& extra_json_fields = "") {
        std::string end_chunk = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
            + json::escape_str(served_name) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":"
            + json::escape_str(finish_reason) + "}],\"usage\":{\"prompt_tokens\":"
            + std::to_string(prompt_len) + ",\"completion_tokens\":" + std::to_string(completion_tokens)
            + ",\"total_tokens\":" + std::to_string(prompt_len + completion_tokens)
            + ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}}"
            + extra_json_fields + "}";
        return send_all(fd, "data: " + end_chunk + "\n\ndata: [DONE]\n\n");
    }

    static json::Value build_chat_completion_response(const std::string& served_name,
                                                      const std::string& full_content,
                                                      const std::string& full_reasoning,
                                                      std::vector<json::Value> tool_calls,
                                                      const std::string& finish_reason,
                                                      int prompt_len,
                                                      int completion_tokens,
                                                      int cached_tokens) {
        json::Value msg;
        msg["role"] = json::Value{json::Value::String, false, 0, "assistant"};
        msg["content"] = json::Value{json::Value::String, false, 0, full_content};
        if (!full_reasoning.empty()) {
            msg["reasoning"] = json::Value{json::Value::String, false, 0, full_reasoning};
            msg["reasoning_content"] = json::Value{json::Value::String, false, 0, full_reasoning};
        }
        if (!tool_calls.empty()) {
            msg["tool_calls"].type = json::Value::Array;
            msg["tool_calls"].arr = std::move(tool_calls);
        }
        json::Value choice;
        choice["index"] = json::Value{json::Value::Number, false, 0};
        choice["message"] = std::move(msg);
        choice["finish_reason"] = json::Value{json::Value::String, false, 0, finish_reason};

        json::Value resp;
        resp["id"] = json::Value{json::Value::String, false, 0, "chatcmpl-warpgrid"};
        resp["object"] = json::Value{json::Value::String, false, 0, "chat.completion"};
        resp["model"] = json::Value{json::Value::String, false, 0, served_name};
        resp["choices"].type = json::Value::Array;
        resp["choices"].arr.push_back(std::move(choice));
        resp["usage"]["prompt_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(prompt_len)};
        resp["usage"]["completion_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(completion_tokens)};
        resp["usage"]["total_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(prompt_len + completion_tokens)};
        resp["usage"]["prompt_tokens_details"]["cached_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(cached_tokens)};
        return resp;
    }

    void run() {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#else
        std::signal(SIGPIPE, SIG_IGN);
#endif
        on_before_start();
        socket_t sfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sfd == kInvalidSocket) {
            throw std::runtime_error("socket creation failed on port " + std::to_string(port_));
        }
        int opt = 1;
#ifdef _WIN32
        // On Windows SO_REUSEADDR allows another local process to bind the same port (hijacking);
        // use SO_EXCLUSIVEADDRUSE instead to prevent port theft.
        ::setsockopt(sfd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
        ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(static_cast<uint16_t>(port_));
        if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            close_fd(sfd);
            throw std::runtime_error("bind failed on port " + std::to_string(port_));
        }
        ::listen(sfd, 128);
        log_listening();
        fflush(stderr);
        while (true) {
            socket_t cfd = ::accept(sfd, nullptr, nullptr);
            if (cfd == kInvalidSocket) continue;
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            std::thread(&HttpServerBase::handle_client, this, cfd).detach();
        }
    }

protected:
    std::string dashboard_cors_headers() const {
        if (!dashboard_enabled_ || dashboard_cors_origin_.empty()) return "";
        if (dashboard_cors_origin_.find_first_of("\r\n") != std::string::npos) return "";
        return "Access-Control-Allow-Origin: " + dashboard_cors_origin_ + "\r\n"
               "Vary: Origin\r\n"
               "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
               "Access-Control-Allow-Methods: GET, OPTIONS\r\n";
    }

    void record_request_telemetry(const RequestTelemetryInput& in) {
        double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - in.t_start).count();
        double gen_ms = std::max(0.0, total_ms - in.ttft_ms);
        double gen_tps = (in.completion_tokens > 1 && gen_ms > 0.0)
            ? ((in.completion_tokens - 1) * 1000.0 / gen_ms)
            : (total_ms > 0.0 ? (in.completion_tokens * 1000.0 / total_ms) : 0.0);
        double mean_a = in.spec_steps > 0
            ? static_cast<double>(in.spec_accepted + in.spec_steps) / static_cast<double>(in.spec_steps)
            : 0.0;

        RequestSpan sp;
        sp.req_id = in.req_id;
        sp.request_id = in.request_id.empty() && in.req_id > 0
            ? ("req-" + std::to_string(in.req_id))
            : in.request_id;
        sp.model = served_name_;
        sp.slot_id = in.slot_id;
        sp.prompt_tokens = in.prompt_tokens;
        sp.cached_tokens = in.cached_tokens;
        sp.completion_tokens = in.completion_tokens;
        sp.ttft_ms = in.ttft_ms;
        sp.total_ms = total_ms;
        sp.gen_tok_per_sec = gen_tps;
        sp.spec_mean_a = mean_a;
        sp.dflash2_active = in.used_dflash2;
        sp.finish_reason = in.cancelled ? "cancelled" : in.finish_reason;
        sp.cancelled = in.cancelled;
        sp.error = in.error;
        sp.start_unix_ns = in.start_unix_ns;
        sp.end_unix_ns = now_unix_ns();

        metrics_.on_request_complete(sp, in.spec_steps, in.spec_drafted, in.spec_accepted);
        otlp_.emit(sp);
        const char* spec_lbl = in.spec_steps > 0 ? (in.used_dflash2 ? "df2" : "dspark") : "off";
        fprintf(stderr,
                "[warpgrid] req slot=%d prompt=%d cached=%d gen=%d ttft=%.1fms tps=%.2f spec=%s(mean_a=%.2f) temp=%.2f finish=%s\n",
                in.slot_id, in.prompt_tokens, in.cached_tokens, in.completion_tokens,
                in.ttft_ms, gen_tps, spec_lbl, mean_a, in.temperature, sp.finish_reason.c_str());
    }

    void handle_client(socket_t fd) {
        std::string buf;
        char tmp[4096];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        std::string method, path;

        while (true) {
            ssize_t n = ::recv(fd, tmp, static_cast<int>(sizeof(tmp)), 0);
            if (n <= 0) break;
            buf.append(tmp, static_cast<size_t>(n));
            if (header_end == std::string::npos) {
                header_end = buf.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string_view hdrs(buf.data(), header_end);
                    std::string_view req_line = hdrs.substr(0, hdrs.find("\r\n"));
                    bool valid_req_line = parse_request_line(req_line, method, path);
                    if (!api_key_.empty()) {
                        bool is_pub = valid_req_line &&
                            (is_public_endpoint(method, path) ||
                             is_dashboard_public_path(method, path, dashboard_enabled_));
                        if (!is_pub && !is_request_authorized(hdrs, api_key_)) {
                            send_unauthorized(fd, dashboard_cors_headers());
                            close_fd(fd);
                            return;
                        }
                    }
                    content_len = parse_content_length(hdrs);
                }
            }
            if (header_end != std::string::npos && buf.size() >= header_end + 4 + content_len) break;
        }
        if (header_end == std::string::npos) { close_fd(fd); return; }

        std::string body = buf.substr(header_end + 4, content_len);

        const std::string cors = dashboard_cors_headers();
        if (dashboard_enabled_ && !dashboard_cors_origin_.empty() && method == "OPTIONS" &&
            (path == "/status" || path == "/metrics" || path == "/health" || path == "/v1/models")) {
            send_text(fd, 204, "text/plain", "", cors);
        } else if (dashboard_enabled_ && method == "GET" && (path == "/dashboard" || path == "/")) {
            send_text(fd, 200, "text/html; charset=utf-8", kDashboardHtml);
        } else if (method == "GET" && path == "/health") {
            send_json(fd, 200, format_health_json(), cors);
        } else if (method == "GET" && path == "/status") {
            send_json(fd, 200, metrics_.format_status_json(), cors);
        } else if (method == "GET" && path == "/metrics") {
            send_text(fd, 200, "text/plain; version=0.0.4; charset=utf-8", metrics_.format_prometheus(), cors);
        } else if (method == "GET" && path == "/v1/models") {
            send_json(fd, 200,
                      "{\"object\":\"list\",\"data\":[{\"id\":" + json::escape_str(served_name_) + ",\"object\":\"model\"}]}",
                      cors);
        } else if (method == "POST" && path == "/v1/chat/completions") {
            try {
                auto req = json::parse(body);
                handle_chat(fd, req);
            } catch (const std::exception& e) {
                metrics_.on_request_error();
                fprintf(stderr, "[warpgrid] req_error 400 %s\n", e.what());
                send_json(fd, 400, std::string("{\"error\":") + json::escape_str(e.what()) + "}");
            }
        } else {
            send_json(fd, 404, "{\"error\":\"not found\"}");
        }
        close_fd(fd);
    }

    virtual void handle_chat(socket_t fd, const json::Value& req) = 0;
    virtual void on_before_start() {}
    virtual void log_listening() const = 0;
};

// Shared UTF-8-safe incremental SSE delta writer + keepalive tracker.
struct SseDeltaEmitter {
    socket_t fd;
    const std::string& served_name;
    bool stream;
    std::chrono::steady_clock::time_point last_write = std::chrono::steady_clock::now();

    bool send_delta(const std::string& field, const std::string& text) {
        if (!stream || text.empty()) return true;
        last_write = std::chrono::steady_clock::now();
        return HttpServerBase::send_sse_delta(fd, served_name, field, text);
    }

    bool push_utf8(const std::string& field, std::string& pending,
                   const std::string& piece, std::string& full_buf) {
        if (piece.empty()) return true;
        pending += piece;
        std::string ready = extract_complete_utf8_prefix(pending);
        if (ready.empty()) return true;
        full_buf += ready;
        return send_delta(field, ready);
    }

    bool flush_utf8(const std::string& field, std::string& pending, std::string& full_buf) {
        if (pending.empty()) return true;
        full_buf += pending;
        bool ok = send_delta(field, pending);
        pending.clear();
        return ok;
    }

    bool send_tool_call(const json::Value& tc, size_t index) {
        if (!stream) return true;
        last_write = std::chrono::steady_clock::now();
        return HttpServerBase::send_sse_tool_call(fd, served_name, tc, index);
    }

    bool maybe_keepalive() {
        auto now = std::chrono::steady_clock::now();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_write).count();
        if (elapsed_ms < kSseKeepaliveIntervalMs) return true;
        if (is_socket_write_broken(fd)) return false;
        last_write = now;
        if (stream && !HttpServerBase::send_all(fd, kSseKeepaliveFrame)) return false;
        return true;
    }
};

} // namespace ink
