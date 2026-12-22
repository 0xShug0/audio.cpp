// What the default server runtime does with a request whose client has gone.
// The sessions dispatch real CPU graphs through the framework helper, so a stop here
// takes the same route as one inside a model.

#include "client_disconnect.h"
#include "runtime.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/session.h"
#include "test_assert.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace {

namespace rt = engine::runtime;
namespace srv = minitts::server;
using engine::test::require;
using engine::test::require_eq;

constexpr auto kDeadline = std::chrono::seconds(20);

// Runs a one-node graph on demand.
class TinyGraph {
public:
    TinyGraph() {
        engine::core::BackendConfig config;
        config.type = engine::core::BackendType::Cpu;
        config.threads = 1;
        backend_ = engine::core::init_backend(config);
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
        params.no_alloc = true;
        context_ = ggml_init(params);
        auto * input = ggml_new_tensor_1d(context_, GGML_TYPE_F32, 4);
        graph_ = ggml_new_graph(context_);
        ggml_build_forward_expand(graph_, ggml_add(context_, input, input));
        buffer_ = ggml_backend_alloc_ctx_tensors(context_, backend_);
    }
    ~TinyGraph() {
        ggml_backend_buffer_free(buffer_);
        ggml_free(context_);
        engine::core::free_backend(backend_);
    }
    TinyGraph(const TinyGraph &) = delete;
    TinyGraph & operator=(const TinyGraph &) = delete;

    ggml_status compute() { return engine::core::compute_backend_graph(backend_, graph_); }

private:
    ggml_backend_t backend_ = nullptr;
    ggml_context * context_ = nullptr;
    ggml_cgraph * graph_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
};

struct Script {
    // Runs inside the session. Returning normally means the session reports success.
    std::function<void(TinyGraph &)> body;
    std::atomic<int> runs{0};
};

rt::TaskResult transcript() {
    rt::TaskResult result;
    result.text_output = rt::Transcript{"done", "en"};
    return result;
}

class ScriptedOfflineSession final : public rt::IOfflineVoiceTaskSession {
public:
    explicit ScriptedOfflineSession(std::shared_ptr<Script> script) : script_(std::move(script)) {}
    std::string family() const override { return "disconnect_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Asr; }
    rt::RunMode run_mode() const override { return rt::RunMode::Offline; }
    void prepare(const rt::SessionPreparationRequest &) override {}
    rt::TaskResult run(const rt::TaskRequest &) override {
        ++script_->runs;
        script_->body(graph_);
        return transcript();
    }

private:
    std::shared_ptr<Script> script_;
    TinyGraph graph_;
};

// Emits partial text until its consumer throws.
class EndlessStreamingSession final : public rt::IStreamingVoiceTaskSession {
public:
    explicit EndlessStreamingSession(std::shared_ptr<Script> script) : script_(std::move(script)) {}
    std::string family() const override { return "disconnect_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Asr; }
    rt::RunMode run_mode() const override { return rt::RunMode::Streaming; }
    void prepare(const rt::SessionPreparationRequest &) override { ++script_->runs; }
    rt::StreamingPolicy streaming_policy() const override {
        rt::StreamingPolicy policy;
        policy.input = rt::StreamingInputKind::None;
        policy.output = rt::StreamingOutputKind::PullEvents;
        return policy;
    }
    std::optional<rt::StreamEvent> next_stream_event() override {
        script_->body(graph_);
        rt::StreamEvent event;
        event.partial_text = rt::Transcript{"more", "en"};
        return event;
    }
    void reset() override {}
    rt::StreamEvent process_audio_chunk(const rt::AudioChunk &) override { return {}; }
    rt::TaskResult finalize() override { return transcript(); }

private:
    std::shared_ptr<Script> script_;
    TinyGraph graph_;
};

}  // namespace

namespace minitts::server {

class ServerRuntimeTestAccess {
public:
    static void install(ServerState & state, std::unique_ptr<rt::IVoiceTaskSession> session) {
        ServerModelConfig config;
        config.id = "fixture";
        config.family = "disconnect_fixture";
        config.task = "asr";
        config.mode = session->run_mode() == rt::RunMode::Streaming ? "streaming" : "offline";
        config.path = "unused";
        auto model = state.make_model(std::move(config));
        model->session = std::move(session);
        model->offline = dynamic_cast<rt::IOfflineVoiceTaskSession *>(model->session.get());
        model->streaming = dynamic_cast<rt::IStreamingVoiceTaskSession *>(model->session.get());
        model->loaded = true;
        state.model_index_.emplace(model->config.id, state.models_.size());
        state.models_.push_back(std::move(model));
    }
    static bool resident(ServerState & state) {
        const auto & model = *state.models_.at(0);
        require(model.loaded.load() == (model.session != nullptr), "loaded flag disagrees with the session");
        return model.session != nullptr;
    }
    static BusyGuard::Lock occupy(ServerState & state) {
        return state.acquire_model_run(*state.models_.at(0), std::nullopt);
    }
};

}  // namespace minitts::server

namespace {

using Access = srv::ServerRuntimeTestAccess;

struct Fixture {
    explicit Fixture(std::function<void(TinyGraph &)> body, bool streaming = false, bool cancel = true)
        : script(std::make_shared<Script>()) {
        script->body = std::move(body);
        srv::ServerConfig config;
        config.backend = engine::core::BackendType::Cpu;
        config.ui_enabled = false;
        config.busy_timeout_ms = 0;
        config.cancel_on_disconnect = cancel;
        state = std::make_unique<srv::ServerState>(config, std::filesystem::temp_directory_path());
        if (streaming) {
            Access::install(*state, std::make_unique<EndlessStreamingSession>(script));
        } else {
            Access::install(*state, std::make_unique<ScriptedOfflineSession>(script));
        }
    }

    srv::HttpResponse send() {
        srv::HttpRequest request;
        request.method = "POST";
        request.path = "/v1/tasks/run";
        request.body = R"({"model":"fixture","request":{"text":"hi"}})";
        request.client_disconnected = [this] { return gone.load(); };
        return state->handle(request);
    }

    std::atomic<bool> gone{false};
    std::shared_ptr<Script> script;
    std::unique_ptr<srv::ServerState> state;
};

// Dispatches graphs until one is refused. Reaching the deadline is a failure.
void compute_until_refused(TinyGraph & graph) {
    const auto deadline = std::chrono::steady_clock::now() + kDeadline;
    while (graph.compute() == GGML_STATUS_SUCCESS) {
        require(std::chrono::steady_clock::now() < deadline, "the run was never stopped");
    }
}

void test_disconnect_stops_an_offline_run(bool model_reports_the_stop) {
    Fixture * current = nullptr;
    Fixture fixture([&](TinyGraph & graph) {
        require(graph.compute() == GGML_STATUS_SUCCESS, "the run must start normally");
        current->gone = true;
        compute_until_refused(graph);
        if (model_reports_the_stop) {
            throw std::runtime_error("graph compute failed");
        }
    });
    current = &fixture;
    const auto response = fixture.send();
    require_eq(response.status, 499, "a stopped run has no result to return: " + response.body);
    require(!Access::resident(*fixture.state), "the interrupted session must not serve another request");
}

void test_connected_client_gets_its_result() {
    Fixture fixture([](TinyGraph & graph) {
        // Longer than one poll, so the watcher has looked at the connection.
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        require(graph.compute() == GGML_STATUS_SUCCESS, "a connected client's run was refused");
    });
    const auto response = fixture.send();
    require_eq(response.status, 200, "connected request failed: " + response.body);
    require(Access::resident(*fixture.state), "a finished run must keep its model");
}

void test_run_that_finishes_first_keeps_its_model() {
    Fixture * current = nullptr;
    Fixture fixture([&](TinyGraph & graph) {
        require(graph.compute() == GGML_STATUS_SUCCESS, "the run must start normally");
        current->gone = true;
        // Let the cancellation land after the last graph.
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    });
    current = &fixture;
    require_eq(fixture.send().status, 200, "a complete result was discarded");
    require(Access::resident(*fixture.state), "nothing was interrupted, so the session is still good");
}

void test_unrelated_failure_is_not_a_disconnect() {
    Fixture fixture([](TinyGraph &) { throw std::runtime_error("model failure"); });
    bool threw = false;
    try {
        (void) fixture.send();
    } catch (const std::runtime_error & error) {
        threw = std::string(error.what()) == "model failure";
    }
    require(threw, "a model failure must keep its own error");
    require(Access::resident(*fixture.state), "a model failure must not unload the model");
}

void test_config_can_disable_cancellation() {
    Fixture fixture([](TinyGraph & graph) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        require(graph.compute() == GGML_STATUS_SUCCESS, "cancel_on_disconnect=false must let the run finish");
    }, /*streaming=*/false, /*cancel=*/false);
    fixture.gone = true;
    require_eq(fixture.send().status, 200, "cancel_on_disconnect=false discarded the result");
    require(Access::resident(*fixture.state), "cancel_on_disconnect=false must keep the model");
}

void test_queued_request_is_dropped() {
    Fixture fixture([](TinyGraph &) {});
    std::optional<srv::BusyGuard::Lock> busy(Access::occupy(*fixture.state));
    int status = 0;
    std::thread client([&] { status = fixture.send().status; });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    fixture.gone = true;
    busy.reset();
    client.join();
    require_eq(status, 499, "an abandoned queued request must be dropped");
    require_eq(fixture.script->runs.load(), 0, "an abandoned queued request reached the model");
    require(Access::resident(*fixture.state), "dropping a queued request must not unload the model");
}

void test_disconnect_stops_a_streaming_session_behind_a_json_route() {
    Fixture * current = nullptr;
    int events = 0;
    const auto deadline = std::chrono::steady_clock::now() + kDeadline;
    Fixture fixture([&](TinyGraph &) {
        require(std::chrono::steady_clock::now() < deadline, "the stream was never stopped");
        if (++events == 3) {
            current->gone = true;
        }
    }, /*streaming=*/true);
    current = &fixture;
    require_eq(fixture.send().status, 499, "a departed client's stream must stop");
    require_eq(events, 3, "the stream must stop at the next event");
    require(Access::resident(*fixture.state), "stopping between events leaves the session usable");
}

}  // namespace

int main() {
    engine::debug::configure_logging({false});
    try {
        test_disconnect_stops_an_offline_run(/*model_reports_the_stop=*/true);
        test_disconnect_stops_an_offline_run(/*model_reports_the_stop=*/false);
        test_connected_client_gets_its_result();
        test_run_that_finishes_first_keeps_its_model();
        test_unrelated_failure_is_not_a_disconnect();
        test_config_can_disable_cancellation();
        test_queued_request_is_dropped();
        test_disconnect_stops_a_streaming_session_behind_a_json_route();
        std::cout << "server_client_disconnect_test: all assertions passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "server_client_disconnect_test: " << error.what() << "\n";
        return 1;
    }
}
