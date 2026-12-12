#include "parallel_runtime.h"
#include "runtime.h"
#include "server_protocol.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/io/json.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace rt = engine::runtime;
namespace srv = minitts::server;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct CapturedRequest {
    std::unordered_map<std::string, std::string> options;
    int run_count = 0;
};

class TimestampGatedAsrSession final : public rt::IOfflineVoiceTaskSession {
public:
    explicit TimestampGatedAsrSession(std::shared_ptr<CapturedRequest> captured)
        : captured_(std::move(captured)) {}

    std::string family() const override { return "multipart_detail_fixture"; }
    rt::VoiceTaskKind task_kind() const override { return rt::VoiceTaskKind::Asr; }
    rt::RunMode run_mode() const override { return rt::RunMode::Offline; }
    void prepare(const rt::SessionPreparationRequest &) override {}

    rt::TaskResult run(const rt::TaskRequest & request) override {
        captured_->options = request.options;
        ++captured_->run_count;

        rt::TaskResult result;
        result.text_output = rt::Transcript{"hello world", "en"};

        const auto return_timestamps = rt::find_option(request.options, {"return_timestamps"});
        if (return_timestamps.has_value() && rt::parse_bool_option(*return_timestamps, "return_timestamps")) {
            rt::WordTimestamp w0;
            w0.word = "hello";
            w0.span.start_sample = 0;
            w0.span.end_sample = 8000;
            w0.confidence = 0.95f;

            rt::WordTimestamp w1;
            w1.word = "world";
            w1.span.start_sample = 8000;
            w1.span.end_sample = 16000;
            w1.confidence = 0.98f;

            result.word_timestamps = {std::move(w0), std::move(w1)};
        }
        return result;
    }

private:
    std::shared_ptr<CapturedRequest> captured_;
};

class TimestampGatedAsrModel final : public rt::ILoadedVoiceModel {
public:
    explicit TimestampGatedAsrModel(std::shared_ptr<CapturedRequest> captured)
        : captured_(std::move(captured)) {
        metadata_.family = "multipart_detail_fixture";
        capabilities_.supported_tasks.push_back({rt::VoiceTaskKind::Asr, {rt::RunMode::Offline}});
    }

    const rt::ModelMetadata & metadata() const noexcept override { return metadata_; }
    const rt::CapabilitySet & capabilities() const noexcept override { return capabilities_; }

    std::unique_ptr<rt::IVoiceTaskSession> create_task_session(
        const rt::TaskSpec &,
        const rt::SessionOptions &) const override {
        return std::make_unique<TimestampGatedAsrSession>(captured_);
    }

private:
    std::shared_ptr<CapturedRequest> captured_;
    rt::ModelMetadata metadata_;
    rt::CapabilitySet capabilities_;
};

class TimestampGatedAsrLoader final : public rt::IVoiceModelLoader {
public:
    explicit TimestampGatedAsrLoader(std::shared_ptr<CapturedRequest> captured)
        : captured_(std::move(captured)) {}

    std::string family() const override { return "multipart_detail_fixture"; }
    bool can_load(const rt::ModelLoadRequest &) const override { return true; }
    rt::ModelInspection inspect(const rt::ModelLoadRequest &) const override { return {}; }

    std::unique_ptr<rt::ILoadedVoiceModel> load(const rt::ModelLoadRequest &) const override {
        return std::make_unique<TimestampGatedAsrModel>(captured_);
    }

private:
    std::shared_ptr<CapturedRequest> captured_;
};

std::string make_test_wav_bytes() {
    rt::AudioBuffer audio;
    audio.sample_rate = 16000;
    audio.channels = 1;
    audio.samples.assign(1600, 0.0f);
    return srv::encode_pcm16_wav_string(audio);
}

srv::HttpRequest make_multipart_request(
    const std::string & path,
    const std::string & model_id,
    const std::string & wav_bytes,
    const std::optional<std::string> & options_field) {
    const std::string boundary = "audiocpp-multipart-detail-boundary";
    std::string body;
    auto add_field = [&](const std::string & name, const std::string & value) {
        body += "--" + boundary + "\r\n";
        body += "Content-Disposition: form-data; name=\"" + name + "\"\r\n\r\n";
        body += value + "\r\n";
    };
    add_field("model", model_id);
    if (options_field.has_value()) {
        add_field("options", *options_field);
    }
    body += "--" + boundary + "\r\n";
    body += "Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n";
    body += "Content-Type: audio/wav\r\n\r\n";
    body += wav_bytes + "\r\n";
    body += "--" + boundary + "--\r\n";

    srv::HttpRequest request;
    request.method = "POST";
    request.path = path;
    request.headers["content-type"] = "multipart/form-data; boundary=" + boundary;
    request.body = std::move(body);
    return request;
}

}  // namespace

namespace minitts::server {

class ServerRuntimeTestAccess {
public:
    static void register_mock_asr(
        ServerState & state,
        const std::string & id,
        const std::filesystem::path & model_path,
        const std::shared_ptr<CapturedRequest> & captured) {
        ServerModelConfig cfg;
        cfg.id = id;
        cfg.family = "multipart_detail_fixture";
        cfg.task = "asr";
        cfg.mode = "offline";
        cfg.path = model_path.string();
        auto model = state.make_model(std::move(cfg));
        model->model = std::make_unique<TimestampGatedAsrModel>(captured);
        model->session = std::make_unique<TimestampGatedAsrSession>(captured);
        model->offline = dynamic_cast<rt::IOfflineVoiceTaskSession *>(model->session.get());
        model->loaded = true;
        state.model_index_.emplace(model->config.id, state.models_.size());
        state.models_.push_back(std::move(model));
    }

    static void register_mock_asr(
        ParallelServerState & state,
        const std::string & id,
        const std::filesystem::path & model_path,
        const std::shared_ptr<CapturedRequest> & captured) {
        auto loader = std::make_shared<TimestampGatedAsrLoader>(captured);
        state.registry_factory_ = [loader] {
            rt::ModelRegistry registry;
            registry.register_loader(loader);
            return registry;
        };
        ServerModelConfig cfg;
        cfg.id = id;
        cfg.family = "multipart_detail_fixture";
        cfg.task = "asr";
        cfg.mode = "offline";
        cfg.path = model_path.string();
        auto model = state.make_model(std::move(cfg));
        state.model_index_.emplace(model->registered_id, state.models_.size());
        state.models_.push_back(std::move(model));
    }
};

}  // namespace minitts::server

namespace {

template <typename StateT>
void verify_runtime(const std::string & label, const std::string & wav_bytes) {
    const auto root = std::filesystem::temp_directory_path() /
        ("audiocpp-multipart-detail-" + label + "-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root / "mock_model");

    srv::ServerConfig config;
    config.backend = engine::core::BackendType::Cpu;
    config.ui_enabled = false;
    config.busy_timeout_ms = 0;

    auto captured = std::make_shared<CapturedRequest>();
    StateT state(config, root);
    srv::ServerRuntimeTestAccess::register_mock_asr(state, "asr-mock", root / "mock_model", captured);

    // 1. Non-streaming multipart /v1/audio/transcriptions/details with options={"return_timestamps":true}
    //    must forward options and return word timestamps + sample_rate.
    {
        const auto res = state.handle(make_multipart_request(
            "/v1/audio/transcriptions/details",
            "asr-mock",
            wav_bytes,
            R"({"return_timestamps":true,"seed":-1})"));
        require(res.status == 200, label + ": expected 200, got " + std::to_string(res.status) + ": " + res.body);
        const auto json = engine::io::json::parse(res.body);
        require(json.find("words") != nullptr && json.find("words")->as_array().size() == 2,
                label + ": expected 2 word timestamps in response: " + res.body);
        require(json.find("sample_rate") != nullptr && json.find("sample_rate")->as_i64() == 16000,
                label + ": expected sample_rate=16000 in response: " + res.body);
        require(captured->options.count("return_timestamps") == 1 &&
                    captured->options.at("return_timestamps") == "true",
                label + ": expected return_timestamps=true in session options");
        require(captured->options.count("seed") == 1 && captured->options.at("seed") != "-1",
                label + ": expected seed=-1 to be resolved before session run");
    }

    // 2. Without options, timestamp-gated model omits words.
    {
        const auto res = state.handle(make_multipart_request(
            "/v1/audio/transcriptions/details",
            "asr-mock",
            wav_bytes,
            std::nullopt));
        require(res.status == 200, label + ": expected 200 without options, got " + std::to_string(res.status));
        const auto json = engine::io::json::parse(res.body);
        require(json.find("words") == nullptr, label + ": expected no words without options: " + res.body);
    }

    // 3. Malformed or non-object options on non-streaming /details must return 400.
    for (const char * bad : {"{bad", "[1]"}) {
        const auto res = state.handle(make_multipart_request(
            "/v1/audio/transcriptions/details",
            "asr-mock",
            wav_bytes,
            std::string(bad)));
        require(res.status == 400, label + ": expected 400 for malformed options '" + bad +
                "', got " + std::to_string(res.status) + ": " + res.body);
    }

    // 4. Plain /v1/audio/transcriptions still ignores multipart options.
    {
        const auto res = state.handle(make_multipart_request(
            "/v1/audio/transcriptions",
            "asr-mock",
            wav_bytes,
            std::string("{bad")));
        require(res.status == 200, label + ": plain route should ignore options, got " +
                std::to_string(res.status) + ": " + res.body);
        const auto json = engine::io::json::parse(res.body);
        require(json.find("words") == nullptr, label + ": plain route must not emit words");
    }

    std::error_code ec;
    std::filesystem::remove_all(root, ec);
}

}  // namespace

int main() {
    engine::debug::configure_logging({false});
    try {
        const std::string wav_bytes = make_test_wav_bytes();
        verify_runtime<srv::ServerState>("legacy", wav_bytes);
        verify_runtime<srv::ParallelServerState>("parallel", wav_bytes);
        std::cout << "server_multipart_detail_options_test: all assertions passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "server_multipart_detail_options_test failed: " << ex.what() << "\n";
        return 1;
    }
}
