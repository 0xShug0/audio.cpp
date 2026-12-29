#include "config.h"
#include "frontend.h"
#include "omp_threads.h"
#include "runtime.h"

#include "engine/framework/io/json.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct OmpObservation {
    int max_threads = 0;
    int team_size = 0;
    bool dynamic = false;
};

OmpObservation observe_omp() {
    OmpObservation obs;
#ifdef _OPENMP
    obs.max_threads = omp_get_max_threads();
    obs.dynamic = omp_get_dynamic() != 0;
    int observed_team = 0;
    #pragma omp parallel
    {
        #pragma omp single
        observed_team = omp_get_num_threads();
    }
    obs.team_size = observed_team;
#endif
    return obs;
}

std::string observation_json(const OmpObservation & obs) {
    return "{\"max_threads\":" + std::to_string(obs.max_threads) +
        ",\"team_size\":" + std::to_string(obs.team_size) +
        ",\"dynamic\":" + (obs.dynamic ? "true" : "false") + "}";
}

void check_observation(const OmpObservation & obs, int expected, const std::string & label) {
#ifdef _OPENMP
    require(
        obs.max_threads == expected,
        label + ": expected omp_get_max_threads()=" + std::to_string(expected) +
            ", got " + std::to_string(obs.max_threads));
    if (obs.dynamic) {
        require(
            obs.team_size >= 1 && obs.team_size <= expected,
            label + ": expected dynamic OpenMP team size in [1," + std::to_string(expected) +
                "], got " + std::to_string(obs.team_size));
    } else {
        require(
            obs.team_size == expected,
            label + ": expected OpenMP team size=" + std::to_string(expected) +
                ", got " + std::to_string(obs.team_size));
    }
#else
    (void) obs;
    (void) expected;
    (void) label;
#endif
}

OmpObservation parse_observation(const std::string & body) {
    const auto parsed = engine::io::json::parse(body);
    OmpObservation obs;
    obs.max_threads = static_cast<int>(parsed.require("max_threads").as_number());
    obs.team_size = static_cast<int>(parsed.require("team_size").as_number());
    obs.dynamic = parsed.require("dynamic").as_bool();
    return obs;
}

class StringStreamWriter final : public minitts::server::HttpStreamWriter {
public:
    void write(std::string_view data) override {
        buffer.append(data);
    }

    std::string buffer;
};

class OmpThreadsProbeFrontend final : public minitts::server::ServerFrontendModule {
public:
    std::string_view name() const override {
        return "omp_threads_probe";
    }

    void pre_process(
        minitts::server::ServerFrontendContext & context,
        minitts::server::ServerFrontendRequest & request) override {
        (void) context;
        if (request.request.method != "GET") {
            return;
        }
        if (request.request.path == "/test/omp") {
            request.response = minitts::server::json_response(observation_json(observe_omp()));
            return;
        }
        if (request.request.path == "/test/omp-mutate") {
#ifdef _OPENMP
            omp_set_num_threads(99);
#endif
            request.response = minitts::server::json_response(observation_json(observe_omp()));
            return;
        }
        if (request.request.path == "/test/omp-stream") {
            minitts::server::HttpResponse response;
            response.status = 200;
            response.content_type = "application/json";
            response.stream_body = [](minitts::server::HttpStreamWriter & writer) {
                writer.write(observation_json(observe_omp()));
            };
            request.response = std::move(response);
            return;
        }
    }
};

void test_scoped_guard_semantics() {
#ifdef _OPENMP
    const int initial = omp_get_max_threads();
    {
        minitts::server::ScopedOmpNumThreads noop_zero(0);
        minitts::server::ScopedOmpNumThreads noop_neg(-3);
        require(omp_get_max_threads() == initial, "non-positive thread count should be a no-op");
    }
    {
        minitts::server::ScopedOmpNumThreads guard(2);
        check_observation(observe_omp(), 2, "scoped guard(2)");
        {
            minitts::server::ScopedOmpNumThreads nested(3);
            check_observation(observe_omp(), 3, "nested scoped guard(3)");
        }
        require(omp_get_max_threads() == 2, "nested guard did not restore outer thread count");
    }
    require(omp_get_max_threads() == initial, "outer guard did not restore initial thread count");

    bool caught = false;
    try {
        minitts::server::ScopedOmpNumThreads guard(2);
        require(omp_get_max_threads() == 2, "guard before throw did not set thread count");
        throw std::runtime_error("forced error");
    } catch (const std::runtime_error &) {
        caught = true;
    }
    require(caught, "expected exception was not caught");
    require(omp_get_max_threads() == initial, "guard did not restore thread count on exception");

    minitts::server::apply_omp_num_threads(2);
    require(omp_get_max_threads() == 2, "apply_omp_num_threads(2) did not update max threads");
    minitts::server::apply_omp_num_threads(initial);
    require(omp_get_max_threads() == initial, "apply_omp_num_threads(initial) did not restore");
#else
    minitts::server::ScopedOmpNumThreads guard(2);
    minitts::server::apply_omp_num_threads(2);
#endif
}

void test_server_state_worker_threads(int configured_threads, minitts::server::ServerState & state) {
    // Run on a fresh std::thread (just like HTTP connection workers) where
    // omp_set_num_threads() was never called on that thread.
    std::exception_ptr worker_error;
    std::thread worker([&] {
        try {
#ifdef _OPENMP
            const int worker_initial = omp_get_max_threads();
#endif
            // 1. Synchronous request path.
            minitts::server::HttpRequest sync_req;
            sync_req.method = "GET";
            sync_req.path = "/test/omp";
            const auto sync_res = state.handle(sync_req);
            require(sync_res.status == 200, "sync probe request failed");
            check_observation(
                parse_observation(sync_res.body),
                configured_threads,
                "worker sync handle()");
#ifdef _OPENMP
            require(
                omp_get_max_threads() == worker_initial,
                "sync handle() leaked OpenMP thread count on worker thread");
#endif

            // 2. Request that mutates omp_set_num_threads() internally must still restore.
            minitts::server::HttpRequest mutate_req;
            mutate_req.method = "GET";
            mutate_req.path = "/test/omp-mutate";
            const auto mutate_res = state.handle(mutate_req);
            require(mutate_res.status == 200, "mutate probe request failed");
#ifdef _OPENMP
            require(
                omp_get_max_threads() == worker_initial,
                "mutating request leaked OpenMP thread count on worker thread");
#endif

            // 3. Streaming response: stream_body runs AFTER handle() returns.
            minitts::server::HttpRequest stream_req;
            stream_req.method = "GET";
            stream_req.path = "/test/omp-stream";
            const auto stream_res = state.handle(stream_req);
            require(stream_res.status == 200 && static_cast<bool>(stream_res.stream_body),
                    "stream probe request did not return stream_body");
#ifdef _OPENMP
            require(
                omp_get_max_threads() == worker_initial,
                "stream handle() leaked OpenMP thread count before stream_body");
#endif
            StringStreamWriter writer;
            stream_res.stream_body(writer);
            check_observation(
                parse_observation(writer.buffer),
                configured_threads,
                "worker stream_body()");
#ifdef _OPENMP
            require(
                omp_get_max_threads() == worker_initial,
                "stream_body() leaked OpenMP thread count on worker thread");
#endif
        } catch (...) {
            worker_error = std::current_exception();
        }
    });
    worker.join();
    if (worker_error) {
        std::rethrow_exception(worker_error);
    }
}

void test_json_config_threads() {
    const auto unique_suffix = std::to_string(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    const auto config_path =
        std::filesystem::temp_directory_path() / ("audiocpp-omp-threads-" + unique_suffix + ".json");
    {
        std::ofstream out(config_path);
        out << "{\n"
               "  \"backend\": \"cpu\",\n"
               "  \"threads\": 3,\n"
               "  \"eager_load_thread\": true,\n"
               "  \"ui\": false,\n"
               "  \"ui_management\": true,\n"
               "  \"models\": []\n"
               "}\n";
    }
    try {
        const auto config = minitts::server::load_server_config(config_path);
        require(config.eager_load_thread, "eager_load_thread was not parsed");
        require(config.threads == 3, "load_server_config did not parse \"threads\": 3");
        minitts::server::ServerState state(config, std::filesystem::current_path());
        test_server_state_worker_threads(3, state);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(config_path, ec);
        throw;
    }
    std::error_code ec;
    std::filesystem::remove(config_path, ec);
}

}  // namespace

namespace minitts::server {

std::unique_ptr<ServerFrontendModule> make_omp_threads_probe_frontend() {
    return std::make_unique<OmpThreadsProbeFrontend>();
}

}  // namespace minitts::server

int main() {
    try {
        test_scoped_guard_semantics();

        minitts::server::ServerConfig config;
        require(!config.eager_load_thread, "temporary loading threads must be opt-in");
        config.backend = engine::core::BackendType::Cpu;
        config.ui_enabled = false;
        config.threads = 2;
        minitts::server::ServerState state(config, std::filesystem::current_path());
        test_server_state_worker_threads(2, state);

        test_json_config_threads();

        std::cout << "server OpenMP threads tests passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "server_omp_threads_test failed: " << ex.what() << "\n";
        return 1;
    }
}
