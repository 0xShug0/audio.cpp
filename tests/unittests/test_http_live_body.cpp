// Framing tests for the incrementally delivered request body used by
// POST /v1/audio/transcriptions/live.
//
// Driven over a real loopback socket against serve_http rather than against the
// streambuf directly: the behaviour under test is the interaction between the
// header parser, the undrained socket and the handler, and a direct unit test of
// the buffer would not cover the part most likely to break.
//
// The cases that matter are the ones where a wrong answer is INVISIBLE. A body
// truncated by a stall, a disconnect or a desynchronised sender must surface as
// an error, because for audio a silently short body is indistinguishable from a
// speaker who simply stopped talking.
//
// Scope, stated so nobody mistakes this for end-to-end coverage: it links
// http.cpp and not the server runtime, so it exercises the framing, the bounds
// and the isolation of other routes — and NOT the `/v1/audio/transcriptions/live`
// route itself, its query-parameter defaults, the PCM adapter, the model
// invocation, or the conversion of a body error into an SSE `error` event. Those
// need a loaded model, are not covered anywhere in this suite, and were verified
// by hand against a running server. Removing the route would not fail this test.

#include "../../app/server/http.h"
#if defined(AUDIOCPP_TEST_PARALLEL_HTTP)
#include "../../app/server/parallel_http.h"
#endif

#include "test_assert.h"
#include "../../app/server/unix_socket_listener.h"
#include <filesystem>
#include <fstream>

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <istream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {

using engine::test::require;
using engine::test::require_eq;

constexpr int kPort = 18094;
std::string unix_path;
constexpr const char * kLivePath = "/v1/audio/transcriptions/live";

// The socket API's handle type is not `int` on Windows, and narrowing it there
// truncates a valid handle.
#ifdef _WIN32
using socket_t = SOCKET;
constexpr socket_t kInvalidSocket = INVALID_SOCKET;
#else
using socket_t = int;
constexpr socket_t kInvalidSocket = -1;
#endif

std::atomic<bool> g_stop{false};
bool stop_requested() {
    return g_stop.load();
}

std::atomic<bool> g_waiting_for_disconnect{false};
std::atomic<bool> g_saw_disconnect{false};

std::string payload(size_t length, unsigned char seed);

// Large enough that a client which stops reading fills every socket buffer.
constexpr size_t kLargeStreamPieces = 256;
constexpr size_t kLargeStreamPieceBytes = 64 * 1024;

// Held while a large stream is written, as the server holds a model.
std::mutex g_model_mutex;
std::atomic<int> g_streams_finished{0};
std::atomic<int> g_streams_failed{0};
std::atomic<int> g_last_stream_ms{0};
std::atomic<int> g_stream_send_timeout_ms{0};

// Reports what the body stream actually yielded, so a test can tell a complete
// body from a truncated one and a truncation from an error.
class EchoHandler final : public minitts::server::IHttpHandler {
public:
    minitts::server::HttpResponse handle(const minitts::server::HttpRequest & request) override {
        if (request.path == "/test/stream") {
            minitts::server::HttpResponse response;
            response.content_type = "text/event-stream";
            response.stream_body = [](minitts::server::HttpStreamWriter & writer) {
                writer.write("data: first\n\n");
                writer.write("data: second\n\n");
            };
            return response;
        }
        if (request.path == "/test/binary-response") {
            minitts::server::HttpResponse response;
            response.status = 200;
            response.content_type = "application/octet-stream";
            response.headers["X-Test-Header"] = "preserved";
            response.body.resize(256 * 1024);
            for (size_t i = 0; i < response.body.size(); ++i) {
                response.body[i] = static_cast<char>((i * 31) & 0xff);
            }
            return response;
        }
        if (request.path == "/test/empty-response") {
            minitts::server::HttpResponse response;
            response.status = 204;
            response.content_type = "text/plain";
            return response;
        }
        if (request.path == "/test/chunked-binary") {
            minitts::server::HttpResponse response;
            response.status = 200;
            response.content_type = "application/octet-stream";
            response.stream_body = [](minitts::server::HttpStreamWriter & writer) {
                writer.write("");
                writer.write("hello");
                std::string bin(1024, '\0');
                for (size_t i = 0; i < bin.size(); ++i) {
                    bin[i] = static_cast<char>((i * 7) & 0xff);
                }
                writer.write(bin);
                writer.write("!");
            };
            return response;
        }
        if (request.path == "/test/large-sse" || request.path == "/test/large-raw") {
            minitts::server::HttpResponse response;
            response.content_type =
                request.path == "/test/large-sse" ? "text/event-stream" : "application/octet-stream";
            response.stream_body = [](minitts::server::HttpStreamWriter & writer) {
                const std::lock_guard<std::mutex> model(g_model_mutex);
                const auto start = std::chrono::steady_clock::now();
                try {
                    for (size_t i = 0; i < kLargeStreamPieces; ++i) {
                        writer.write(payload(kLargeStreamPieceBytes, static_cast<unsigned char>(i)));
                    }
                } catch (const std::exception &) {
                    g_streams_failed.fetch_add(1);
                    // The client reads again by now. A recipe can still write from another thread.
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                    writer.write("late");
                    return;
                }
                g_last_stream_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start).count());
                g_streams_finished.fetch_add(1);
            };
            return response;
        }
        if (request.path == "/test/failing-sse" || request.path == "/test/large-failing-sse") {
            minitts::server::HttpResponse response;
            response.content_type = "text/event-stream";
            const size_t extra =
                request.path == "/test/large-failing-sse" ? kLargeStreamPieces * kLargeStreamPieceBytes : 0;
            response.stream_body = [extra](minitts::server::HttpStreamWriter & writer) {
                writer.write("data: first\n\n");
                throw std::runtime_error("model failed" + std::string(extra, 'x'));
            };
            return response;
        }
        if (request.path == "/test/failing-raw" || request.path == "/test/failing-raw-empty") {
            minitts::server::HttpResponse response;
            response.content_type = "application/octet-stream";
            const bool write_first = request.path == "/test/failing-raw";
            response.stream_body = [write_first](minitts::server::HttpStreamWriter & writer) {
                if (write_first) {
                    writer.write("first");
                }
                throw std::runtime_error("model failed");
            };
            return response;
        }
        if (request.body_stream && request.query == "raw-echo") {
            minitts::server::HttpResponse response;
            response.content_type = "application/octet-stream";
            response.stream_body = [input = request.body_stream](minitts::server::HttpStreamWriter & writer) {
                char buffer[4096];
                while (input->read(buffer, sizeof(buffer)) || input->gcount() > 0) {
                    writer.write(std::string_view(buffer, static_cast<size_t>(input->gcount())));
                }
            };
            return response;
        }
        if (request.path == "/test/disconnect") {
            // The default transport can report a departed client on a buffered body.
            if (!request.client_disconnected) {
                return minitts::server::json_response("{\"probe\":false}");
            }
            if (request.query == "stay") {
                const bool gone = request.client_disconnected();
                return minitts::server::json_response(gone ? "{\"gone\":true}" : "{\"gone\":false}");
            }
            g_waiting_for_disconnect = true;
            for (int attempt = 0; attempt < 200 && !g_saw_disconnect; ++attempt) {
                g_saw_disconnect = request.client_disconnected();
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            g_waiting_for_disconnect = false;
            return minitts::server::json_response("{}");
        }
        if (request.path == "/test/throw") {
            throw std::runtime_error("controlled handler error");
        }
        if (request.body_stream && request.query == "reject") {
            return minitts::server::json_response("{}", 400);
        }
        if (request.body_stream && request.query == "echo") {
            minitts::server::HttpResponse response;
            response.stream_body = [input = request.body_stream](minitts::server::HttpStreamWriter & writer) {
                std::ostringstream body;
                body << input->rdbuf();
                writer.write(body.str());
            };
            return response;
        }
        if (request.body_stream == nullptr) {
            return minitts::server::json_response(
                "{\"stream\":false,\"buffered\":" + std::to_string(request.body.size()) + "}");
        }
        std::string body;
        try {
            char buffer[4096];
            while (request.body_stream->read(buffer, sizeof(buffer)) || request.body_stream->gcount() > 0) {
                body.append(buffer, static_cast<size_t>(request.body_stream->gcount()));
            }
        } catch (const std::exception & ex) {
            return minitts::server::json_response(
                std::string("{\"error\":\"") + ex.what() + "\"}");
        }
        size_t sum = 0;
        for (const unsigned char byte : body) {
            sum += byte;
        }
        return minitts::server::json_response(
            "{\"stream\":true,\"bytes\":" + std::to_string(body.size()) +
            ",\"sum\":" + std::to_string(sum) + "}");
    }

    // Stands in for the server's per-model resolution: a request naming
    // `model=tight` gets tightened bounds, everything else the defaults. The real
    // handler reads them from config; what matters here is that the transport asks,
    // and that what it is told actually takes effect.
    minitts::server::LiveIngestLimits live_ingest_limits(
        const minitts::server::HttpRequest & request) const override {
        limits_queries.fetch_add(1);
        if (request.query.find("model=nocap") != std::string::npos) {
            // Not reachable through config, which rejects it — but the transport must
            // not depend on config having done so.
            minitts::server::LiveIngestLimits nocap;
            nocap.max_chunk_bytes = 0;
            return nocap;
        }
        if (request.query.find("model=tiny") != std::string::npos) {
            // Small enough that a single hex digit exceeds it, which is where the
            // chunk-size guard used to underflow.
            minitts::server::LiveIngestLimits tiny;
            tiny.max_chunk_bytes = 1;
            return tiny;
        }
        if (request.query.find("model=tight") == std::string::npos) {
            return {};
        }
        minitts::server::LiveIngestLimits tight;
        tight.max_chunk_bytes = 1024;
        tight.max_body_bytes = 4096;
        return tight;
    }

    int stream_send_timeout_ms() const override {
        return g_stream_send_timeout_ms.load();
    }

    mutable std::atomic<int> limits_queries{0};
};

void close_socket(socket_t handle) {
#ifdef _WIN32
    closesocket(handle);
#else
    close(handle);
#endif
}

// Retries rather than trusting a fixed startup sleep: the listener becomes ready
// on its own thread, and a sleep long enough to always win is either flaky or
// wasteful.
socket_t connect_to_server() {
#ifndef _WIN32
    if (!unix_path.empty()) {
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        std::memcpy(address.sun_path, unix_path.c_str(), unix_path.size() + 1);
        for (int attempt = 0; attempt < 200; ++attempt) {
            const socket_t handle = socket(AF_UNIX, SOCK_STREAM, 0);
            require(handle != kInvalidSocket, "could not create Unix client socket");
            if (connect(handle, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0) {
                return handle;
            }
            close_socket(handle);
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        throw std::runtime_error("could not connect to the Unix test server");
    }
#endif
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(kPort));
    inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    for (int attempt = 0; attempt < 200; ++attempt) {
        const socket_t handle = socket(AF_INET, SOCK_STREAM, 0);
        require(handle != kInvalidSocket, "could not create client socket");
        if (connect(handle, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == 0) {
            return handle;
        }
        close_socket(handle);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    require(false, "could not connect to the test server");
    return kInvalidSocket;
}

void send_raw(socket_t handle, const std::string & data) {
    size_t offset = 0;
    while (offset < data.size()) {
#ifdef _WIN32
        const int written = send(handle, data.data() + offset, static_cast<int>(data.size() - offset), 0);
#else
        const ssize_t written = send(handle, data.data() + offset, data.size() - offset, 0);
#endif
        require(written > 0, "send to the test server failed");
        offset += static_cast<size_t>(written);
    }
}

// A positive pause makes a slow client that never stops reading.
std::string read_reply(socket_t handle, size_t pause_every = 0, int pause_ms = 0) {
    std::string reply;
    char buffer[4096];
    size_t next_pause = pause_every;
    for (;;) {
        if (pause_every > 0 && reply.size() >= next_pause) {
            next_pause += pause_every;
            std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
        }
#ifdef _WIN32
        const int received = recv(handle, buffer, sizeof(buffer), 0);
#else
        const ssize_t received = recv(handle, buffer, sizeof(buffer), 0);
#endif
        if (received <= 0) {
            break;
        }
        reply.append(buffer, static_cast<size_t>(received));
    }
    return reply;
}

std::string headers_for(const char * path, bool chunked) {
    std::string out = std::string("POST ") + path + " HTTP/1.1\r\nHost: test\r\n";
    out += chunked ? "Transfer-Encoding: chunked\r\n" : "Content-Length: 0\r\n";
    return out + "\r\n";
}

// Same, with a verbatim Transfer-Encoding value, for testing how the header is parsed.
std::string headers_with_encoding(const char * path, const std::string & encoding) {
    return std::string("POST ") + path + " HTTP/1.1\r\nHost: test\r\nTransfer-Encoding: " +
           encoding + "\r\n\r\n";
}

// Sends `body` as one chunk per entry and returns the server's reply.
std::string round_trip(const std::vector<std::string> & chunks, bool terminate = true,
                       const char * path = kLivePath, const std::string & raw_tail = {}) {
    std::string request = headers_for(path, true);
    for (const auto & piece : chunks) {
        std::ostringstream frame;
        frame << std::hex << piece.size() << "\r\n" << piece << "\r\n";
        request += frame.str();
    }
    if (!raw_tail.empty()) {
        request += raw_tail;
    }
    if (terminate) {
        request += "0\r\n\r\n";
    }
    // Invalid fixtures can be rejected before the body finishes arriving.
    // Submit the complete fixture before reading its specific error response.
    const socket_t handle = connect_to_server();
    send_raw(handle, request);
    if (!terminate) {
#ifdef _WIN32
        shutdown(handle, SD_SEND);
#else
        shutdown(handle, SHUT_WR);
#endif
    }
    const std::string reply = read_reply(handle);
    close_socket(handle);
    return reply;
}

#if !defined(AUDIOCPP_TEST_PARALLEL_HTTP)
// Returns the body of a chunked reply. `complete` is false without the final chunk.
std::string dechunk(const std::string & reply, bool & complete) {
    complete = false;
    std::string body;
    size_t at = reply.find("\r\n\r\n");
    require(at != std::string::npos, "chunked reply has no headers");
    at += 4;
    for (;;) {
        const size_t end = reply.find("\r\n", at);
        if (end == std::string::npos) {
            return body;
        }
        const size_t size = std::stoul(reply.substr(at, end - at), nullptr, 16);
        if (size == 0) {
            complete = reply.compare(end, std::string::npos, "\r\n\r\n") == 0;
            return body;
        }
        body.append(reply, end + 2, size);
        at = end + 2 + size + 2;
        if (at > reply.size()) {
            return body;
        }
    }
}

constexpr int kStreamSendTimeoutMs = 2000;

// A fixed receive buffer keeps the kernel from absorbing a large stream.
socket_t connect_with_small_buffer() {
    const socket_t handle = connect_to_server();
    const int receive_bytes = 64 * 1024;
    setsockopt(handle, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char *>(&receive_bytes), sizeof(receive_bytes));
    return handle;
}
#endif

bool contains(const std::string & haystack, const std::string & needle) {
    return haystack.find(needle) != std::string::npos;
}

std::string payload(size_t length, unsigned char seed) {
    std::string out;
    out.reserve(length);
    for (size_t i = 0; i < length; ++i) {
        out.push_back(static_cast<char>((seed + i) % 251));
    }
    return out;
}

size_t byte_sum(const std::string & data) {
    size_t sum = 0;
    for (const unsigned char byte : data) {
        sum += byte;
    }
    return sum;
}

}  // namespace

int main(int argc, char ** argv) {
#ifndef _WIN32
    std::filesystem::path directory;
    if (argc == 2 && std::string(argv[1]) == "--unix") {
        char pattern[] = "/tmp/audiocpp-uds-XXXXXX";
        const auto created = ::mkdtemp(pattern);
        require(created != nullptr, "could not create Unix socket test directory");
        directory = created;
        unix_path = (directory / "http.sock").string();
        // Failure must not remove an existing file or an active listener.
        const auto occupied = (directory / "occupied").string();
        { std::ofstream file(occupied); file << "keep"; }
        bool rejected = false;
        try { minitts::server::UnixSocketListener listener(occupied); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "existing file was accepted as a socket path");
        std::ifstream file(occupied); std::string contents; file >> contents;
        require(contents == "keep", "existing file changed after failed bind");
        file.close(); std::filesystem::remove(occupied);
        for (const auto & invalid : {std::string{}, std::string(256, 'x'), std::string("bad\0path", 8)}) {
            rejected = false;
            try { minitts::server::UnixSocketListener listener(invalid); }
            catch (const std::runtime_error &) { rejected = true; }
            require(rejected, "invalid Unix socket path was accepted");
        }
        {
            minitts::server::UnixSocketListener owner(unix_path);
            rejected = false;
            try { minitts::server::UnixSocketListener duplicate(unix_path); }
            catch (const std::runtime_error &) { rejected = true; }
            require(rejected && std::filesystem::is_socket(unix_path), "failed bind removed active listener");
        }
        require(!std::filesystem::exists(unix_path), "listener did not clean up its socket");
        {
            minitts::server::UnixSocketListener owner(unix_path);
            std::filesystem::remove(unix_path);
            std::ofstream replacement(unix_path); replacement << "replacement";
        }
        require(std::filesystem::is_regular_file(unix_path), "cleanup removed a replacement file");
        std::filesystem::remove(unix_path);
    }
#endif
    const std::string host = unix_path.empty() ? "127.0.0.1" : "unix:" + unix_path;
#if defined(SIGPIPE)
    std::signal(SIGPIPE, SIG_IGN);
#endif
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    EchoHandler handler;
    // The server default, spelled out rather than pulled from config.h so this test
    // keeps linking the transport alone. It bounds a Content-Length body and never
    // the incremental one under test, which has its own LiveIngestLimits.
    constexpr uint64_t kMaxBufferedBody = 2ull * 1024ull * 1024ull * 1024ull;
    std::thread server([&] {
#if defined(AUDIOCPP_TEST_PARALLEL_HTTP)
        minitts::server::serve_parallel_http(host, kPort, handler, stop_requested, kMaxBufferedBody);
#else
        minitts::server::serve_http(host, kPort, handler, stop_requested, kMaxBufferedBody);
#endif
    });
    try {
    // No startup sleep: connect_to_server() retries until the listener is up.

    const std::string interim = "HTTP/1.1 100 Continue\r\n\r\n";
    const auto connect_for_expect = [] {
        const auto handle = connect_to_server();
#ifdef _WIN32
        const DWORD timeout = 3000;
#else
        const timeval timeout{3, 0};
#endif
        if (setsockopt(handle, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&timeout), sizeof(timeout)) != 0) {
            close_socket(handle);
            require(false, "could not set receive timeout");
        }
        return handle;
    };
    const auto upload = [&](const std::string & path, bool chunked, const std::string & expected) {
        const auto handle = connect_for_expect();
        send_raw(handle, "POST " + path + " HTTP/1.1\r\nHost: test\r\nExpect: 100-Continue\r\n" +
                         (chunked ? "Transfer-Encoding: chunked\r\n\r\n" : "Content-Length: 4\r\n\r\n"));
        std::string first;
        while (first.size() < interim.size()) {
            char buf[32];
            const auto n = recv(handle, buf, static_cast<int>(interim.size() - first.size()), 0);
            if (n <= 0) break;
            first.append(buf, static_cast<size_t>(n));
        }
        if (first != interim) {
            close_socket(handle);
            require(false, "expected 100 Continue before uploading to " + path + ", got " + first);
        }
        send_raw(handle, chunked ? "4\r\nabcd\r\n0\r\n\r\n" : "abcd");
        const auto reply = read_reply(handle);
        close_socket(handle);
        require(reply.find("HTTP/1.1 200 OK") == 0 && !contains(reply, interim) && contains(reply, expected),
                "unexpected upload response: " + reply);
    };
    upload("/v1/audio/speech", false, "\"buffered\":4");
    upload("/v1/audio/speech", true, "\"buffered\":4");
    upload(kLivePath, true, "\"bytes\":4");
    upload(std::string(kLivePath) + "?echo", true, "abcd");

    const auto final_only = [&](const std::string & request, const std::string & status) {
        const auto handle = connect_for_expect();
        send_raw(handle, request);
        const auto reply = read_reply(handle);
        close_socket(handle);
        require(reply.find("HTTP/1.1 " + status) == 0 && !contains(reply, interim), "unexpected response: " + reply);
    };
    const std::string headers = "POST / HTTP/1.1\r\nHost: test\r\nExpect: 100-continue\r\nContent-Length: ";
    final_only(headers + "0\r\n\r\n", "200");
    final_only(headers + "bad\r\n\r\n", "400");
    final_only(headers + std::to_string(kMaxBufferedBody + 1) + "\r\n\r\n", "413");
    final_only("POST / HTTP/1.0\r\nExpect: 100-continue\r\nContent-Length: 4\r\n\r\nabcd", "200");
    final_only(std::string("POST ") + kLivePath +
               "?reject HTTP/1.1\r\nHost: test\r\nExpect: 100-continue\r\nTransfer-Encoding: chunked\r\n\r\n", "400");

    {
        const auto handle = connect_to_server();
        send_raw(handle, "GET /test/stream HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        const auto reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "200 OK"), "stream request failed: " + reply);
        require(contains(reply, "text/event-stream"), "stream content type was lost");
        require(contains(reply, "data: first\n\n") && contains(reply, "data: second\n\n"),
            "stream response lost an event: " + reply);
        require(reply.size() >= 5 && reply.substr(reply.size() - 5) == "0\r\n\r\n",
            "chunked stream did not terminate correctly");
    }

    // A handler can tell a waiting client from one that closed the connection.
    {
        auto handle = connect_to_server();
        send_raw(handle, "POST /test/disconnect?stay HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
        const auto reply = read_reply(handle);
        close_socket(handle);
#if defined(AUDIOCPP_TEST_PARALLEL_HTTP)
        require(contains(reply, "{\"probe\":false}"), "parallel transport must leave the probe unset: " + reply);
#else
        require(contains(reply, "{\"gone\":false}"), "a waiting client was reported gone: " + reply);

        handle = connect_to_server();
        send_raw(handle, "POST /test/disconnect HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
        for (int attempt = 0; attempt < 200 && !g_waiting_for_disconnect; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        require(g_waiting_for_disconnect && !g_saw_disconnect, "the handler did not start with a live client");
        close_socket(handle);
        for (int attempt = 0; attempt < 200 && g_waiting_for_disconnect; ++attempt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        require(g_saw_disconnect, "a closed connection was not reported to the handler");
#endif
    }

    // Large non-streaming binary response (with embedded NUL bytes) must arrive
    // byte-identical with accurate Content-Length and custom headers preserved.
    {
        const auto handle = connect_to_server();
        send_raw(handle, "GET /test/binary-response HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        const auto reply = read_reply(handle);
        close_socket(handle);
        const auto sep = reply.find("\r\n\r\n");
        require(sep != std::string::npos, "binary response missing header terminator");
        const std::string headers = reply.substr(0, sep);
        const std::string body = reply.substr(sep + 4);
        require(contains(headers, "HTTP/1.1 200 OK"), "binary response status wrong: " + headers);
        require(contains(headers, "Content-Length: 262144"), "binary response Content-Length wrong: " + headers);
        require(contains(headers, "X-Test-Header: preserved"), "binary response lost custom header");
        require(body.size() == 256 * 1024, "binary response body size mismatch");
        for (size_t i = 0; i < body.size(); ++i) {
            require(body[i] == static_cast<char>((i * 31) & 0xff),
                    "binary response byte mismatch at offset " + std::to_string(i));
        }
    }

    // Empty non-streaming response (204 No Content).
    {
        const auto handle = connect_to_server();
        send_raw(handle, "GET /test/empty-response HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        const auto reply = read_reply(handle);
        close_socket(handle);
        const auto sep = reply.find("\r\n\r\n");
        require(sep != std::string::npos, "empty response missing header terminator");
        require(contains(reply.substr(0, sep), "HTTP/1.1 204 No Content"), "empty response status wrong");
        require(contains(reply.substr(0, sep), "Content-Length: 0"), "empty response Content-Length wrong");
        require(reply.size() == sep + 4, "empty response unexpectedly had body bytes");
    }

    // Chunked streaming response with empty, ASCII, and 1024-byte (0x400) binary
    // chunks must emit exact hex chunk framing and preserve embedded NUL bytes.
    {
        const auto handle = connect_to_server();
        send_raw(handle, "GET /test/chunked-binary HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        const auto reply = read_reply(handle);
        close_socket(handle);
        const auto sep = reply.find("\r\n\r\n");
        require(sep != std::string::npos, "chunked binary response missing header terminator");
        require(contains(reply.substr(0, sep), "Transfer-Encoding: chunked"),
                "chunked binary response missing Transfer-Encoding");
        std::string expected = "5\r\nhello\r\n400\r\n";
        for (size_t i = 0; i < 1024; ++i) {
            expected.push_back(static_cast<char>((i * 7) & 0xff));
        }
        expected += "\r\n1\r\n!\r\n0\r\n\r\n";
        require(reply.substr(sep + 4) == expected, "chunked binary framing mismatch");
    }

    // Handler exception must serialize a 500 error response cleanly.
    {
        const auto handle = connect_to_server();
        send_raw(handle, "GET /test/throw HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        const auto reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "HTTP/1.1 500 Internal Server Error"), "throw response status wrong: " + reply);
        require(contains(reply, "controlled handler error"), "throw response body missing error message: " + reply);
    }

    // A body split into several chunks must arrive byte-identical and complete.
    {
        const std::string a = payload(5000, 7);
        const std::string b = payload(3000, 61);
        const std::string reply = round_trip({a, b});
        require(contains(reply, "\"stream\":true"), "live path should expose a body stream");
        require(
            contains(reply, "\"bytes\":" + std::to_string(a.size() + b.size())),
            "multi-chunk body should arrive complete: " + reply);
        require(
            contains(reply, "\"sum\":" + std::to_string(byte_sum(a) + byte_sum(b))),
            "multi-chunk body should arrive byte-identical: " + reply);
    }

    // A single chunk far larger than the 8 KiB receive buffer, so the chunk is
    // assembled across many recv() calls rather than found whole in one.
    {
        const std::string big = payload(300'000, 11);
        const std::string reply = round_trip({big});
        require(contains(reply, "\"bytes\":" + std::to_string(big.size())),
                "a chunk spanning many receives should arrive complete: " + reply);
        require(contains(reply, "\"sum\":" + std::to_string(byte_sum(big))),
                "a chunk spanning many receives should arrive intact: " + reply);
    }

    // Drives total consumed bytes past the 64 KiB mark at which the de-framer
    // compacts its pending buffer. Compaction shifts the bytes the reader has not
    // consumed yet, so a mistake here silently corrupts or drops audio rather than
    // failing loudly — and it cannot happen at all in the small-payload cases.
    {
        std::vector<std::string> chunks;
        size_t total = 0;
        size_t sum = 0;
        for (int i = 0; i < 80; ++i) {
            chunks.push_back(payload(4096, static_cast<unsigned char>(i * 7)));
            total += chunks.back().size();
            sum += byte_sum(chunks.back());
        }
        require(total > 4 * 64 * 1024, "compaction case must exceed the compaction threshold");
        const std::string reply = round_trip(chunks);
        require(contains(reply, "\"bytes\":" + std::to_string(total)),
                "body spanning several compactions should be complete: " + reply);
        require(contains(reply, "\"sum\":" + std::to_string(sum)),
                "compaction must not corrupt or drop unconsumed bytes: " + reply);
    }

    // Many small chunks exercise the path where several chunks arrive inside a
    // single recv().
    {
        std::vector<std::string> chunks;
        size_t total = 0;
        size_t sum = 0;
        for (int i = 0; i < 40; ++i) {
            chunks.push_back(payload(97, static_cast<unsigned char>(i)));
            total += chunks.back().size();
            sum += byte_sum(chunks.back());
        }
        const std::string reply = round_trip(chunks);
        require(contains(reply, "\"bytes\":" + std::to_string(total)), "many small chunks: " + reply);
        require(contains(reply, "\"sum\":" + std::to_string(sum)), "many small chunks intact: " + reply);
    }

    // Chunk extensions are legal and must be ignored rather than parsed as size.
    {
        const socket_t handle = connect_to_server();
        send_raw(handle, headers_for(kLivePath, true));
        send_raw(handle, "4;name=value\r\nabcd\r\n0\r\n\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "\"bytes\":4"), "chunk extensions should be ignored: " + reply);
    }

    // Trailer headers after the terminating chunk are legal.
    {
        const socket_t handle = connect_to_server();
        send_raw(handle, headers_for(kLivePath, true));
        send_raw(handle, "4\r\nwxyz\r\n0\r\nX-Trailer: value\r\n\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "\"bytes\":4"), "trailers should be accepted: " + reply);
    }

    // Each malformed case asserts the SPECIFIC diagnostic, not merely that something
    // failed. Half-closing the connection to end these requests would itself produce
    // an error, so a bare "did it fail" check would pass even with the guard removed
    // — it would just be failing later, for the wrong reason.

    // A peer that closes without the terminating chunk must NOT look like a clean
    // end of body — that is the silent-truncation failure this endpoint cannot have.
    {
        const std::string reply = round_trip({payload(2000, 3)}, /*terminate=*/false);
        require(contains(reply, "closed before the terminating chunk"),
                "premature close must be an error, not a short body: " + reply);
    }

    // A declared size that would overflow size_t must be rejected before any
    // arithmetic on it, not wrap into a tiny length.
    {
        const std::string reply = round_trip({}, /*terminate=*/false, kLivePath, "ffffffffffffffff\r\nX");
        require(contains(reply, "chunk size exceeds the maximum"),
                "overflowing chunk size must be rejected by the size guard: " + reply);
    }

    // A chunk larger than the per-chunk cap must be rejected by its declared size,
    // before the data behind it is waited for.
    {
        const std::string reply = round_trip({}, /*terminate=*/false, kLivePath, "1000000\r\n");
        require(contains(reply, "chunk size exceeds the maximum"),
                "oversized chunk must be rejected by the size guard: " + reply);
    }

    // Chunk data must be CRLF-terminated; otherwise a desynchronised sender's
    // payload can be silently reinterpreted as framing.
    {
        const std::string reply = round_trip({}, /*terminate=*/false, kLivePath, "4\r\nabcdXX0\r\n\r\n");
        require(contains(reply, "not terminated by CRLF"),
                "chunk not CRLF-terminated must be rejected: " + reply);
    }

    // A non-hex size is a protocol error rather than an empty body.
    {
        const std::string reply = round_trip({}, /*terminate=*/false, kLivePath, "zz\r\n");
        require(contains(reply, "invalid chunk size"),
                "invalid chunk size must be rejected: " + reply);
    }

    // The header names a transfer-coding, so it must be matched as a token rather
    // than searched for as a substring. "notchunked" is not chunked, and a chain
    // like "gzip, chunked" is chunked framing around bytes this server cannot
    // decode — de-framing that and handing the result to the PCM decoder would
    // turn compressed data into confident nonsense. Both must decline the
    // incremental path rather than accept it.
    for (const std::string encoding : {"notchunked", "chunked-garbage", "gzip, chunked"}) {
        const socket_t handle = connect_to_server();
        send_raw(handle, headers_with_encoding(kLivePath, encoding) + "4\r\nabcd\r\n0\r\n\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "\"stream\":false"),
                "Transfer-Encoding \"" + encoding + "\" must not select the incremental path: " + reply);
    }

    // The same unsupported chain split across two header lines must be rejected the
    // same way. Repeated field lines mean one comma-separated list, so a parser that
    // overwrites instead of combining sees a bare "chunked" and accepts what it just
    // rejected on a single line.
    {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 std::string("POST ") + kLivePath +
                     " HTTP/1.1\r\nHost: test\r\nTransfer-Encoding: gzip\r\n"
                     "Transfer-Encoding: chunked\r\n\r\n4\r\nabcd\r\n0\r\n\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "\"stream\":false"),
                "a transfer-coding chain split across header lines must not select the "
                "incremental path: " + reply);
    }

    // Conflicting Content-Length headers must be rejected (RFC 9112 §6.3), while
    // identical duplicate Content-Length headers remain valid.
    {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
                 "Content-Length: 4\r\nContent-Length: 10\r\n\r\nabcd");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "400 Bad Request") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "conflicting Content-Length headers"),
                "conflicting Content-Length headers must return 400 Bad Request: " + reply);
    }
    {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
                 "Content-Length: 4\r\nContent-Length: 4\r\n\r\nabcd");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "200 OK") && contains(reply, "\"buffered\":4"),
                "identical duplicate Content-Length headers should succeed: " + reply);
    }

    // Client-side framing errors must return 4xx (not 500 Internal Server Error).
    {
        const socket_t handle = connect_to_server();
        send_raw(handle, "INVALID_REQUEST_LINE\r\n\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "400 Bad Request") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "invalid HTTP request line"),
                "invalid HTTP request line must return 400 Bad Request: " + reply);
    }
    for (const char * bad_cl : {"abc", "-5"}) {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 std::string("POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\nContent-Length: ") +
                 bad_cl + "\r\n\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "400 Bad Request") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "invalid Content-Length header"),
                std::string("invalid Content-Length '") + bad_cl + "' must return 400 Bad Request: " + reply);
    }
    {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
                 "Content-Length: 999999999999\r\n\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "413 Payload Too Large") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "request body exceeds the maximum"),
                "oversize Content-Length must return 413 Payload Too Large: " + reply);
    }
    {
        const socket_t handle = connect_to_server();
        std::string huge_header = "GET /health HTTP/1.1\r\nHost: test\r\nX-Pad: ";
        huge_header.append(1024 * 1024 + 64, 'a');
        send_raw(handle, huge_header);
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "431 Request Header Fields Too Large") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "HTTP headers exceed 1 MiB"),
                "oversize headers must return 431 Request Header Fields Too Large: " + reply);
    }

    // Buffered chunked framing/size errors must also return 4xx (not 500).
    {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
                 "Transfer-Encoding: chunked\r\n\r\nzz\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "400 Bad Request") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "invalid chunk size"),
                "invalid chunk size must return 400 Bad Request: " + reply);
    }
    {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
                 "Transfer-Encoding: chunked\r\n\r\n4\r\nabcdXX");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "400 Bad Request") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "not terminated by CRLF"),
                "missing chunk CRLF must return 400 Bad Request: " + reply);
    }
    {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
                 "Transfer-Encoding: chunked\r\n\r\n" + std::string(9000, 'a') + "\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "400 Bad Request") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "oversized chunk header"),
                "oversized chunk header must return 400 Bad Request: " + reply);
    }
    {
        const socket_t handle = connect_to_server();
        send_raw(handle,
                 "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\n"
                 "Transfer-Encoding: chunked\r\n\r\n100000000\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "413 Payload Too Large") &&
                contains(reply, "invalid_request_error") &&
                contains(reply, "chunk size exceeds the maximum"),
                "oversized chunk size must return 413 Payload Too Large: " + reply);
    }

    // A header terminator (\r\n\r\n) split across separate receives must still be
    // found by the incremental header scan.
    {
        const socket_t handle = connect_to_server();
        send_raw(handle, "POST /v1/audio/speech HTTP/1.1\r\nHost: test\r\nContent-Length: 4\r\n\r");
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        send_raw(handle, "\nabcd");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "200 OK") && contains(reply, "\"buffered\":4"),
                "split header terminator should parse cleanly: " + reply);
    }

    // A chunk header line past the cap must be rejected, including when its
    // terminator arrives in the same receive as the bytes that exceed it.
    {
        const std::string reply =
            round_trip({}, /*terminate=*/false, kLivePath, std::string(9000, 'a') + ";x\r\n");
        require(contains(reply, "oversized chunk header"),
                "an over-long chunk header line must be rejected: " + reply);
    }

    // Every other endpoint must be untouched: a chunked request elsewhere still
    // goes through the ordinary buffered path, with no body stream published.
    {
        const socket_t handle = connect_to_server();
        send_raw(handle, headers_for("/v1/audio/speech", true));
        send_raw(handle, "4\r\nabcd\r\n0\r\n\r\n");
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(
            contains(reply, "\"stream\":false"),
            "only the live endpoint may consume an incremental body: " + reply);
        // Current upstream de-frames non-live chunked bodies before dispatch.
        // Both listeners must return the complete four-byte buffered payload.
        require(
            contains(reply, "\"buffered\":4"),
            "chunked bodies on other routes must keep their existing handling: " + reply);
    }

    // Limits are resolved per request, not compiled in. The same 2000-byte chunk is
    // fine under the defaults and rejected once the handler tightens max_chunk_bytes
    // for this request — which is the whole point of the per-model override.
    {
        const std::string chunk = payload(2000, 3);
        const std::string relaxed = round_trip({chunk}, true, kLivePath);
        require(contains(relaxed, "\"bytes\":2000"),
                "a 2000-byte chunk is within the default per-chunk cap: " + relaxed);

        const std::string tightened =
            round_trip({chunk}, true, "/v1/audio/transcriptions/live?model=tight");
        require(contains(tightened, "chunk size exceeds the maximum"),
                "a handler-supplied per-chunk cap must be enforced: " + tightened);
    }

    // Same for the whole-body cap, which is a separate axis: each chunk is legal on
    // its own and only their total crosses the bound.
    {
        const std::vector<std::string> chunks(6, payload(1000, 11));
        const std::string relaxed = round_trip(chunks, true, kLivePath);
        require(contains(relaxed, "\"bytes\":6000"),
                "6000 bytes is within the default body cap: " + relaxed);

        const std::string tightened =
            round_trip(chunks, true, "/v1/audio/transcriptions/live?model=tight");
        require(contains(tightened, "exceeded its maximum size"),
                "a handler-supplied body cap must be enforced: " + tightened);
    }

    // A cap smaller than one hex digit's value must still reject. `cap - value`
    // underflows for any cap below the digit, so at cap=1 a declared `f` used to be
    // accepted outright — a 15-byte chunk against a 1-byte bound.
    {
        const std::string reply =
            round_trip({}, /*terminate=*/false, "/v1/audio/transcriptions/live?model=tiny",
                       "f\r\n123456789012345\r\n");
        require(contains(reply, "chunk size exceeds the maximum"),
                "a chunk cap below the digit value must not underflow: " + reply);
    }

    // The body cap must count bytes that arrived alongside the headers. A body short
    // enough to fit in the first receive never calls receive_more(), so a cap checked
    // only there is skipped by exactly the request most likely to be probing it.
    {
        std::string request = headers_for("/v1/audio/transcriptions/live?model=tight", true);
        for (int i = 0; i < 6; ++i) {
            std::ostringstream frame;
            frame << std::hex << 1000 << "\r\n" << payload(1000, 23) << "\r\n";
            request += frame.str();
        }
        request += "0\r\n\r\n";
        // One write, so headers and the whole 6000-byte body land in a single recv().
        const socket_t handle = connect_to_server();
        send_raw(handle, request);
        const std::string reply = read_reply(handle);
        close_socket(handle);
        require(contains(reply, "exceeded its maximum size"),
                "a fully prefetched body must still be measured against the cap: " + reply);
    }

    // A zero per-chunk cap must not disable the overflow guard. Config rejects a 0,
    // but a Limits built in code could still carry one, and this parse is the last
    // thing between a declared SIZE_MAX and `size + 2` wrapping to 1.
    {
        const std::string reply =
            round_trip({}, /*terminate=*/false, "/v1/audio/transcriptions/live?model=nocap",
                       "ffffffffffffffff\r\n");
        require(contains(reply, "chunk size exceeds the maximum"),
                "a zero max_chunk_bytes must fall back to a real cap, not disable it: " + reply);
    }

    // Asked for only when the request actually opts into an incremental body: every
    // other route must not pay for a lookup it cannot use.
    {
        const int before = handler.limits_queries.load();
        const socket_t handle = connect_to_server();
        send_raw(handle, headers_for("/v1/audio/speech", true));
        send_raw(handle, "4\r\nabcd\r\n0\r\n\r\n");
        (void) read_reply(handle);
        close_socket(handle);
        require_eq(
            handler.limits_queries.load(),
            before,
            "live-ingest limits must not be resolved for a non-live route");
    }

#if !defined(AUDIOCPP_TEST_PARALLEL_HTTP)
    // A streamed response is written while the model is held, so a client that stops
    // reading must be dropped, and one that is only slow must not be.
    {
        std::string expected;
        for (size_t i = 0; i < kLargeStreamPieces; ++i) {
            expected += payload(kLargeStreamPieceBytes, static_cast<unsigned char>(i));
        }
        g_stream_send_timeout_ms = kStreamSendTimeoutMs;
        for (const std::string path : {"/test/large-sse", "/test/large-raw"}) {
            const int failed = g_streams_failed.load();
            const socket_t stalled = connect_with_small_buffer();
            send_raw(stalled, headers_for(path.c_str(), false));
            for (int attempt = 0; attempt < 1200 && g_streams_failed.load() == failed; ++attempt) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            const bool dropped = g_streams_failed.load() == failed + 1;
            if (!dropped) {
                close_socket(stalled);
            }
            require(dropped, "a client that stopped reading must not hold the model: " + path);
            bool complete = true;
            const std::string partial = dechunk(read_reply(stalled), complete);
            close_socket(stalled);
            require(!complete, "a dropped stream must not look complete: " + path);
            require(expected.compare(0, partial.size(), partial) == 0,
                    "a dropped stream must hold only stream bytes: " + path);

            for (const int pause_ms : {0, 100}) {
                const int finished = g_streams_finished.load();
                const socket_t handle = connect_with_small_buffer();
                send_raw(handle, headers_for(path.c_str(), false));
                const std::string body = dechunk(read_reply(handle, 512 * 1024, pause_ms), complete);
                close_socket(handle);
                require(complete && body == expected,
                        "a client that keeps reading must get the whole stream: " + path);
                require_eq(g_streams_finished.load(), finished + 1, "stream must finish: " + path);
                require(pause_ms == 0 || g_last_stream_ms.load() > kStreamSendTimeoutMs,
                        "the slow client must take longer than the send timeout");
            }
        }

        // A model failure is not a send failure: the client still gets the error event
        // and a complete body.
        const socket_t handle = connect_to_server();
        send_raw(handle, headers_for("/test/failing-sse", false));
        bool complete = false;
        const std::string body = dechunk(read_reply(handle), complete);
        close_socket(handle);
        require(complete && contains(body, "data: first") && contains(body, "model failed"),
                "a failed stream must end with an error event: " + body);

        // The error event itself can time out. No second response may follow the headers.
        const socket_t late = connect_with_small_buffer();
        send_raw(late, headers_for("/test/large-failing-sse", false));
        std::this_thread::sleep_for(std::chrono::milliseconds(kStreamSendTimeoutMs * 5 / 2));
        const std::string reply = read_reply(late);
        close_socket(late);
        g_stream_send_timeout_ms = 0;
        require(contains(reply, "HTTP/1.1 200") && !contains(reply, "HTTP/1.1 500"),
                "a stream that started must not turn into an error response");

        // A failing non-SSE stream (such as stream_format=audio) has no in-band error
        // framing, so it must close without the terminating zero chunk instead of
        // looking like a complete empty or truncated body.
        for (const std::string path : {"/test/failing-raw", "/test/failing-raw-empty"}) {
            const socket_t raw = connect_to_server();
            send_raw(raw, headers_for(path.c_str(), false));
            const std::string raw_reply = read_reply(raw);
            close_socket(raw);
            bool raw_complete = true;
            const std::string raw_body = dechunk(raw_reply, raw_complete);
            require(raw_reply.find("HTTP/1.1 200 OK") == 0 && !contains(raw_reply, "HTTP/1.1 500"),
                    "failed raw stream should not append a second status line: " + path);
            require(!contains(raw_reply, "model failed"),
                    "failed raw stream must not inject error text into binary output: " + path);
            require(!raw_complete,
                    "failed raw stream must not send a terminating zero chunk: " + path);
            const std::string expected_partial = path == "/test/failing-raw" ? "first" : "";
            require_eq(raw_body, expected_partial,
                       "failed raw stream should preserve only bytes written before failure: " + path);
        }

        // Same when a live chunked upload fails mid-body behind a non-SSE stream,
        // while a properly terminated live upload completes normally.
        {
            const std::string live_chunk = payload(4096, 5);
            const std::string ok_reply = round_trip(
                {live_chunk, "tail"}, /*terminate=*/true, "/v1/audio/speech/live?raw-echo");
            bool ok_complete = false;
            const std::string ok_body = dechunk(ok_reply, ok_complete);
            require(ok_reply.find("HTTP/1.1 200 OK") == 0 && ok_complete &&
                        ok_body == live_chunk + "tail",
                    "complete live upload behind a non-SSE stream should finish cleanly");

            const std::string live_reply = round_trip(
                {live_chunk, "abcd"}, /*terminate=*/false, "/v1/audio/speech/live?raw-echo");
            bool live_complete = true;
            const std::string live_body = dechunk(live_reply, live_complete);
            require(live_reply.find("HTTP/1.1 200 OK") == 0 && !contains(live_reply, "HTTP/1.1 500"),
                    "failed live raw stream should not append a second status line");
            require(!live_complete && live_body == live_chunk,
                    "truncated live upload behind a non-SSE stream must not look complete");
        }
    }
#endif

    } catch (const std::exception & error) {
        std::cerr << "framing failure: " << error.what() << '\n';
        g_stop.store(true); server.join(); return 1;
    }
    g_stop.store(true);
    server.join();
#ifndef _WIN32
    if (!unix_path.empty()) {
        require(!std::filesystem::exists(unix_path), "graceful shutdown left the Unix socket behind");
        { minitts::server::UnixSocketListener restarted(unix_path); }
        require(!std::filesystem::exists(unix_path), "restarted listener did not clean up");
        std::filesystem::remove(directory);
    }
#endif
    std::cout << "http_live_body_test: all cases passed\n";
    return 0;
}
