#include "config.h"
#include "cors.h"
#include "runtime.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_invalid_policy(const std::string & spec) {
    bool threw = false;
    try {
        (void) minitts::server::CorsOriginPolicy::parse(spec);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "expected CorsOriginPolicy::parse to reject: '" + spec + "'");
}

void test_policy_parsing_and_matching() {
    const auto disabled = minitts::server::CorsOriginPolicy::parse("");
    require(!disabled.enabled(), "empty cors_origins should be disabled");
    require(disabled.match_origin("http://localhost:3000").empty(), "disabled policy matched origin");

    const auto wildcard = minitts::server::CorsOriginPolicy::parse("*");
    require(wildcard.enabled(), "wildcard cors_origins should be enabled");
    require(wildcard.match_origin("http://localhost:3000") == "http://localhost:3000", "wildcard did not echo origin");
    require(wildcard.match_origin("https://studio.example.com") == "https://studio.example.com", "wildcard did not echo https origin");
    require(wildcard.match_origin("").empty(), "wildcard matched empty origin");
    require(wildcard.match_origin("http://evil.com\r\nX-Injected: 1").empty(), "wildcard accepted CRLF in origin");

    const auto allowlist = minitts::server::CorsOriginPolicy::parse(
        "http://localhost:3000, https://studio.example.com:8443 , http://[::1]:5173, https://example.com");
    require(allowlist.enabled(), "allowlist should be enabled");
    require(allowlist.match_origin("http://localhost:3000") == "http://localhost:3000", "failed to match first origin");
    require(allowlist.match_origin("https://studio.example.com:8443") == "https://studio.example.com:8443", "failed to match second origin");
    require(allowlist.match_origin("http://[::1]:5173") == "http://[::1]:5173", "failed to match IPv6 origin");
    require(allowlist.match_origin("https://example.com") == "https://example.com", "failed to match host without port");
    require(allowlist.match_origin("http://localhost:3001").empty(), "matched wrong port");
    require(allowlist.match_origin("https://localhost:3000").empty(), "matched wrong scheme");
    require(allowlist.match_origin("http://localhost:3000.evil.com").empty(), "matched prefix spoof");
    require(allowlist.match_origin("http://localhost:3000/").empty(), "matched origin with trailing slash");

    const std::vector<std::string> invalid_specs = {
        " ",
        ",",
        "http://localhost:3000,",
        ",http://localhost:3000",
        "http://localhost:3000,,https://example.com",
        "*,http://localhost:3000",
        "http://localhost:3000,*",
        "localhost:3000",
        "ftp://example.com",
        "file://localhost",
        "javascript://alert(1)",
        "http://localhost:3000/",
        "http://localhost:3000/path",
        "http://localhost:3000?a=1",
        "http://localhost:3000#frag",
        "http://user@localhost:3000",
        "http://localhost:0",
        "http://localhost:65536",
        "http://localhost:abc",
        "http://localhost:",
        "http://",
        "https://",
        "http://[]",
        "http://[::1",
        "http://[::1]:99999",
        "http://local host:3000",
        "http://localhost:3000\r\nX-Test: 1",
    };
    for (const auto & spec : invalid_specs) {
        require_invalid_policy(spec);
    }
}

void test_server_state_cors_handling() {
    minitts::server::ServerConfig config;
    config.backend = engine::core::BackendType::Cpu;
    config.ui_enabled = false;
    config.cors_origins = "http://localhost:3000, https://studio.example.com:8443";
    minitts::server::ServerState state(config, std::filesystem::current_path());

    // Matching origin on GET /health
    {
        minitts::server::HttpRequest req;
        req.method = "GET";
        req.path = "/health";
        req.headers["origin"] = "http://localhost:3000";
        const auto res = state.handle(req);
        require(res.status == 200, "GET /health failed");
        const auto acao = res.headers.find("Access-Control-Allow-Origin");
        require(acao != res.headers.end() && acao->second == "http://localhost:3000",
                "missing/wrong Access-Control-Allow-Origin for allowed origin");
        const auto vary = res.headers.find("Vary");
        require(vary != res.headers.end() && vary->second == "Origin",
                "missing Vary: Origin header");
    }

    // Matching second origin on OPTIONS preflight
    {
        minitts::server::HttpRequest req;
        req.method = "OPTIONS";
        req.path = "/v1/models";
        req.headers["origin"] = "https://studio.example.com:8443";
        const auto res = state.handle(req);
        require(res.status == 204, "OPTIONS preflight did not return 204 for allowed origin");
        const auto acao = res.headers.find("Access-Control-Allow-Origin");
        require(acao != res.headers.end() && acao->second == "https://studio.example.com:8443",
                "preflight missing/wrong Access-Control-Allow-Origin");
        const auto vary = res.headers.find("Vary");
        require(vary != res.headers.end() && vary->second == "Origin",
                "preflight missing Vary: Origin");
    }

    // Matching origin preserves CORS headers on error responses (404)
    {
        minitts::server::HttpRequest req;
        req.method = "GET";
        req.path = "/v1/does-not-exist";
        req.headers["origin"] = "http://localhost:3000";
        const auto res = state.handle(req);
        require(res.status == 404, "unknown route did not return 404");
        const auto acao = res.headers.find("Access-Control-Allow-Origin");
        require(acao != res.headers.end() && acao->second == "http://localhost:3000",
                "error response lost Access-Control-Allow-Origin");
    }

    // Disallowed origin gets Vary: Origin (so caches do not reuse across origins),
    // no Access-Control-Allow-Origin, and OPTIONS returns 404 (ui_enabled=false).
    {
        minitts::server::HttpRequest req;
        req.method = "GET";
        req.path = "/health";
        req.headers["origin"] = "https://evil.example.com";
        const auto res = state.handle(req);
        require(res.status == 200, "GET /health failed for non-CORS origin");
        require(res.headers.find("Access-Control-Allow-Origin") == res.headers.end(),
                "disallowed origin unexpectedly received Access-Control-Allow-Origin");
        const auto vary = res.headers.find("Vary");
        require(vary != res.headers.end() && vary->second == "Origin",
                "disallowed origin response missing Vary: Origin");
    }
    {
        minitts::server::HttpRequest req;
        req.method = "OPTIONS";
        req.path = "/v1/models";
        req.headers["origin"] = "https://evil.example.com";
        const auto res = state.handle(req);
        require(res.status == 404, "OPTIONS preflight should be rejected for disallowed origin");
        require(res.headers.find("Access-Control-Allow-Origin") == res.headers.end(),
                "rejected preflight unexpectedly set Access-Control-Allow-Origin");
        const auto vary = res.headers.find("Vary");
        require(vary != res.headers.end() && vary->second == "Origin",
                "rejected preflight missing Vary: Origin");
    }

    // Missing Origin header gets Vary: Origin (prevents shared caches from serving
    // a headerless response to a later allowed Origin) and no Access-Control-Allow-Origin.
    for (const std::string & path : {std::string("/health"), std::string("/v1/models")}) {
        minitts::server::HttpRequest req;
        req.method = "GET";
        req.path = path;
        const auto res = state.handle(req);
        require(res.status == 200, "GET " + path + " without origin failed");
        require(res.headers.find("Access-Control-Allow-Origin") == res.headers.end(),
                "request without Origin unexpectedly received Access-Control-Allow-Origin");
        const auto vary = res.headers.find("Vary");
        require(vary != res.headers.end() && vary->second == "Origin",
                "request without Origin missing Vary: Origin on " + path);
    }

    // Wildcard CORS also sends Vary: Origin even when Origin is absent.
    {
        minitts::server::ServerConfig wildcard_config;
        wildcard_config.backend = engine::core::BackendType::Cpu;
        wildcard_config.ui_enabled = false;
        wildcard_config.cors_origins = "*";
        minitts::server::ServerState wildcard_state(wildcard_config, std::filesystem::current_path());

        minitts::server::HttpRequest no_origin_req;
        no_origin_req.method = "GET";
        no_origin_req.path = "/v1/models";
        const auto res = wildcard_state.handle(no_origin_req);
        require(res.status == 200, "wildcard GET /v1/models without origin failed");
        require(res.headers.find("Access-Control-Allow-Origin") == res.headers.end(),
                "wildcard request without Origin unexpectedly set Access-Control-Allow-Origin");
        const auto vary = res.headers.find("Vary");
        require(vary != res.headers.end() && vary->second == "Origin",
                "wildcard request without Origin missing Vary: Origin");
    }

    // Disabled CORS omits both Access-Control-Allow-Origin and Vary.
    {
        minitts::server::ServerConfig disabled_config;
        disabled_config.backend = engine::core::BackendType::Cpu;
        disabled_config.ui_enabled = false;
        disabled_config.cors_origins = "";
        minitts::server::ServerState disabled_state(disabled_config, std::filesystem::current_path());

        minitts::server::HttpRequest req;
        req.method = "GET";
        req.path = "/v1/models";
        req.headers["origin"] = "http://localhost:3000";
        const auto res = disabled_state.handle(req);
        require(res.status == 200, "disabled CORS GET /v1/models failed");
        require(res.headers.find("Access-Control-Allow-Origin") == res.headers.end(),
                "disabled CORS unexpectedly set Access-Control-Allow-Origin");
        require(res.headers.find("Vary") == res.headers.end(),
                "disabled CORS unexpectedly set Vary");
    }
}

void test_vary_header_preservation() {
    {
        std::unordered_map<std::string, std::string> headers;
        minitts::server::append_vary_origin(headers);
        require(headers.size() == 1 && headers.at("Vary") == "Origin",
                "append_vary_origin failed on empty headers");
    }
    {
        std::unordered_map<std::string, std::string> headers = {{"Vary", "Accept-Encoding"}};
        minitts::server::append_vary_origin(headers);
        require(headers.size() == 1 && headers.at("Vary") == "Accept-Encoding, Origin",
                "append_vary_origin did not preserve existing Vary value");
    }
    {
        std::unordered_map<std::string, std::string> headers = {{"vary", "Accept-Encoding"}};
        minitts::server::append_vary_origin(headers);
        require(headers.size() == 1 && headers.at("vary") == "Accept-Encoding, Origin",
                "append_vary_origin duplicated lowercase vary header key");
    }
    {
        std::unordered_map<std::string, std::string> headers = {{"Vary", "Accept-Encoding, origin"}};
        minitts::server::append_vary_origin(headers);
        require(headers.at("Vary") == "Accept-Encoding, origin",
                "append_vary_origin duplicated existing Origin token");
    }
    {
        std::unordered_map<std::string, std::string> headers = {{"Vary", "*"}};
        minitts::server::append_vary_origin(headers);
        require(headers.at("Vary") == "*",
                "append_vary_origin modified Vary: *");
    }
    {
        std::unordered_map<std::string, std::string> headers = {{"Vary", "   "}};
        minitts::server::append_vary_origin(headers);
        require(headers.at("Vary") == "Origin",
                "append_vary_origin did not normalize whitespace-only Vary");
    }
}

void test_json_config_cors_origins() {
    const auto unique_suffix = std::to_string(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    const auto write_and_load = [&](const std::string & tag, const std::string & cors_json) {
        const auto path = std::filesystem::temp_directory_path() /
            ("audiocpp-cors-" + tag + "-" + unique_suffix + ".json");
        {
            std::ofstream out(path);
            out << "{\n"
                   "  \"backend\": \"cpu\",\n"
                   "  \"ui\": false,\n"
                   "  \"ui_management\": true,\n"
                   "  \"cors_origins\": " << cors_json << ",\n"
                   "  \"models\": []\n"
                   "}\n";
        }
        try {
            const auto cfg = minitts::server::load_server_config(path);
            std::error_code ec;
            std::filesystem::remove(path, ec);
            return cfg;
        } catch (...) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
            throw;
        }
    };

    const auto from_string = write_and_load(
        "str", "\"http://localhost:3000, http://127.0.0.1:5173\"");
    const auto str_policy = minitts::server::CorsOriginPolicy::parse(from_string.cors_origins);
    require(str_policy.match_origin("http://127.0.0.1:5173") == "http://127.0.0.1:5173",
            "JSON string cors_origins did not match");

    const auto from_array = write_and_load(
        "arr", "[\"http://localhost:3000\", \"https://studio.example.com\"]");
    const auto arr_policy = minitts::server::CorsOriginPolicy::parse(from_array.cors_origins);
    require(arr_policy.match_origin("http://localhost:3000") == "http://localhost:3000" &&
            arr_policy.match_origin("https://studio.example.com") == "https://studio.example.com" &&
            arr_policy.match_origin("https://other.example.com").empty(),
            "JSON array cors_origins did not match expected origins");

    const auto from_empty_array = write_and_load("empty-arr", "[]");
    require(from_empty_array.cors_origins.empty(), "empty cors_origins array should disable CORS");

    for (const auto & bad_json : {
             std::string("\"http://localhost:3000/\""),
             std::string("[\"http://localhost:3000,http://127.0.0.1:5173\"]"),
             std::string("[123]"),
             std::string("true"),
         }) {
        bool threw = false;
        try {
            (void) write_and_load("bad", bad_json);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, "expected load_server_config to reject cors_origins: " + bad_json);
    }
}

}  // namespace

int main() {
    try {
        test_policy_parsing_and_matching();
        test_vary_header_preservation();
        test_server_state_cors_handling();
        test_json_config_cors_origins();
        std::cout << "server CORS tests passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "server_cors_test failed: " << ex.what() << "\n";
        return 1;
    }
}
