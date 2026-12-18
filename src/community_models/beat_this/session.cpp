#include "engine/community_models/beat_this/session.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "network.h"
#include "processing.h"
#include <chrono>

namespace engine::community_models::beat_this {
namespace {
class BeatThisSession final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
  public:
    BeatThisSession(runtime::TaskSpec task, const runtime::SessionOptions & options, std::shared_ptr<const ModelAssets> assets,
                   std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), contract_(std::move(contract)),
          network_(*assets, execution_context()) {
        runtime::validate_spec_backed_session_options(options, *contract_, "beat_this", "Beat This!");
        if (task.task != runtime::VoiceTaskKind::Midi || task.mode != runtime::RunMode::Offline)
            throw runtime::InvalidRequestError("Beat This! supports offline beat tracking");
    }
    std::string family() const override {
        return "beat_this";
    }
    runtime::VoiceTaskKind task_kind() const override {
        return task_.task;
    }
    runtime::RunMode run_mode() const override {
        return task_.mode;
    }
    void prepare(const runtime::SessionPreparationRequest & request) override {
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Beat This!");
        mark_prepared();
    }
    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        require_prepared("Beat This! run");
        const auto start = std::chrono::steady_clock::now();
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "Beat This!");
        if (!request.option_arrays.empty())
            throw runtime::InvalidRequestError("Beat This! options must be scalar values");
        if (!request.audio_input)
            throw runtime::InvalidRequestError("Beat This! requires valid input audio");
        if (runtime::find_option(request.options, {"output_format"}).value_or("json") != "json")
            throw runtime::InvalidRequestError("Beat This! output_format must be json");
        const auto & audio = *request.audio_input;
        const auto mel = log_mel(audio.samples, audio.sample_rate, audio.channels, execution_context().config().threads);
        const auto events = minimal(track(mel, [&](const auto & chunk) { return network_.predict(chunk); }));
        auto array = [](const std::vector<double> & times) {
            io::json::Value::Array values;
            for (double t : times) values.push_back(io::json::Value::make_number(t));
            return io::json::Value::make_array(std::move(values));
        };
        auto json = io::json::Value::make_object({{"beats", array(events.beats)}, {"downbeats", array(events.downbeats)}});
        runtime::TaskResult result;
        result.custom_schema_output = runtime::CustomSchemaOutput{"beat_this.beats.v1", json};
        result.artifact_output = runtime::make_text_artifact(
            runtime::ArtifactKind::Custom, "result", io::json::stringify(json),
            {{"mime", "application/json"}, {"extension", "json"}, {"format", "beat_this.beats.v1"}});
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(start));
        return result;
    }

  private:
    runtime::TaskSpec task_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    Network network_;
};
} // namespace
std::shared_ptr<runtime::IVoiceModelLoader> make_beat_this_loader() {
    runtime::SpecBackedVoiceModelConfig<ModelAssets> config;
    config.family = "beat_this";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const ModelAssets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<BeatThisSession>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}
} // namespace engine::community_models::beat_this
